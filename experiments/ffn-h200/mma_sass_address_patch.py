"""Assemble and apply a small SASS address-register patch to one sm_86 kernel.

The surrounding cubin, all other kernels, and code offsets are preserved.
The optional --registers argument also changes two register-count metadata
fields for this kernel. This uses CuAssembler's instruction encoder, not its
full cubin reassembler; CUDA 13.2 emits forms absent from its stock repository.
See the experiment's reproduction notes for the pinned tool and local fixes.

Encoder: CuAssembler https://github.com/cloudcores/CuAssembler at commit
96a9f72baf00f40b9b299653fcef8d3e2b4a3d49, MIT license. Its CUDA 13.2
compatibility patch and license are in third_party/cuassembler/.
"""
import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

from elftools.elf.elffile import ELFFile
from CuAsm.CuControlCode import CuControlCode
from CuAsm.CuInsAssemblerRepos import CuInsAssemblerRepos
from CuAsm.CuSMVersion import CuSMVersion

KERNEL = '_Z20mma_exp_store_volumeILi1ELb1ELi1EEvPK6__halfPfS3_Pyiiii'
SECTION = '.text.' + KERNEL
DESC_BIT = 1 << (64 + 37)
LINE = re.compile(r'^\s*\[(?P<control>B[^]]+)\]\s*/\*(?P<pc>[0-9a-f]+)\*/\s*(?P<asm>.*?;)\s*$')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def parse_kernel(path):
    text = path.read_text()
    begin = text.index('// --------------------- ' + SECTION)
    end = text.find('// --------------------- .text.', begin + 1)
    section = text[begin:end if end != -1 else None]
    reg_match = re.search(r'SHI_REGISTERS=(\d+)', section)
    assert reg_match and int(reg_match.group(1)) == 40
    assert not re.search(r'(?<![\w])R(?:38|39)(?!\d)', section), 'R38:R39 must be unused originally'
    result = {}
    for line in section.splitlines():
        match = LINE.match(line)
        if match:
            instruction = re.sub(r'\s*;\s*$', ';', match['asm'].strip())
            result[int(match['pc'], 16)] = (match['control'], instruction)
    return result


def wait_for(control, indices):
    fields = control.split(':')
    fields[0] = 'B' + ''.join(str(i) if i in indices else '-' for i in range(6))
    return ':'.join(fields)


def read_barrier(control, index):
    fields = control.split(':')
    fields[1] = 'R' + str(index)
    return ':'.join(fields)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cubin', required=True, type=Path)
    parser.add_argument('--cuasm', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--pairs', required=True, choices=(2, 3, 4, 6), type=int)
    parser.add_argument('--registers', type=int,
                        help='declared register count; defaults to the tested minimum for each pair count')
    parser.add_argument('--allow-unsafe-regcount', action='store_true',
                        help='allow a smaller count for failure diagnostics only')
    args = parser.parse_args()
    minimum = {2: 40, 3: 42, 4: 44, 6: 48}[args.pairs]
    if args.registers is None:
        args.registers = minimum
    if not 40 <= args.registers <= 255:
        parser.error('register count must be between 40 and 255')
    if args.registers < minimum and not args.allow_unsafe_regcount:
        parser.error(f'{args.pairs} pairs require at least {minimum} registers in this experiment')

    lines = parse_kernel(args.cuasm)
    regs = (36, 20, 38, 40, 42, 44)[:args.pairs]
    bar = {reg: i if i >= 2 else 1 - i for i, reg in enumerate(regs)}
    changes = {}

    # copy 0 reads R36:R37; track it until that pair is overwritten again.
    control, asm = lines[0x710]
    assert asm == '@P2 STG.E.128 desc[UR4][R36.64], R16;'
    changes[0x710] = (read_barrier(control, 1), asm)
    assert lines[0x760][1] == '@P0 STG.E.128 desc[UR4][R20.64], R16;'
    previous = 20  # copy 1

    # copies 2..13: read the current address, write a different address pair,
    # then issue the same predicated store with the same data R16..R19.
    for copy in range(2, 14):
        pc = 0x790 + (copy - 2) * 0x30
        old_control, old_asm = lines[pc]
        assert old_asm == 'IMAD.WIDE R20, R22, 0x4, R20;'
        dest = regs[copy % len(regs)]
        # Extra pairs are unused outside this loop; drain their last reads at
        # 0x09c0, so their first assignment in each iteration needs no wait.
        prior_store = set() if copy < args.pairs else {bar[dest]}
        changes[pc] = (wait_for(old_control, prior_store),
                       f'IMAD.WIDE R{dest}, R22, 0x4, R{previous};')
        store_control, store_asm = lines[pc + 0x10]
        assert 'STG.E.128 desc[UR4][R20.64], R16;' in store_asm
        changes[pc + 0x10] = (read_barrier(store_control, bar[dest]),
                              store_asm.replace('[R20.64]', f'[R{dest}.64]'))
        previous = dest
    assert previous == 20

    # copy 14 reuses R36; also drain the extra read barriers before the next
    # iteration. R0 remains for the existing wait at 0x09e0, and copy 15
    # keeps the original code and barrier.
    control, asm = lines[0x9c0]
    assert asm == 'IMAD.WIDE R36, R22, 0x4, R20;'
    changes[0x9c0] = (wait_for(control, set(range(1, args.pairs))), asm)

    raw = args.cubin.read_bytes()
    with args.cubin.open('rb') as f:
        elf = ELFFile(f)
        section = elf.get_section_by_name(SECTION)
        assert section is not None
        offset, code = int(section.header.sh_offset), section.data()
        section_index = next(i for i, s in enumerate(elf.iter_sections()) if s.name == SECTION)
        section_info_offset = int(elf.header.e_shoff) + section_index * int(elf.header.e_shentsize) + 44
        symtab = elf.get_section_by_name('.symtab')
        symbol_index = next(i for i, s in enumerate(symtab.iter_symbols()) if s.name == KERNEL)
        info = elf.get_section_by_name('.nv.info')
        record = struct.pack('<HHII', 0x2f04, 8, symbol_index, 40)  # EIATTR_REGCOUNT
        assert info.data().count(record) == 1
        nvinfo_count_offset = int(info.header.sh_offset) + info.data().index(record) + 8

    repo = CuInsAssemblerRepos(arch='sm_86')
    repo.setToDefaultInsAsmDict()
    arch = CuSMVersion(86)
    output = bytearray(raw)
    records = []
    for pc, (new_control, new_asm) in sorted(changes.items()):
        old_control, old_asm = lines[pc]
        original = int.from_bytes(code[pc:pc + 16], 'little')

        def encode(control, instruction):
            opcode = repo.assemble(pc, instruction)
            encoded = int.from_bytes(arch.mergeCtrlCodes([opcode], [CuControlCode.encode(control)]), 'little')
            # CuAssembler exposes a hidden cache descriptor bit to nvdisasm;
            # preserve this bit from the real cubin rather than the hacked view.
            if 'STG.E.128' in instruction:
                encoded = (encoded & ~DESC_BIT) | (original & DESC_BIT)
            return encoded

        assert encode(old_control, old_asm) == original, f'Original did not round-trip at {pc:#x}'
        candidate = encode(new_control, new_asm)
        output[offset + pc:offset + pc + 16] = candidate.to_bytes(16, 'little')
        records.append({'pc': f'0x{pc:04x}', 'old_control': old_control,
                        'old_sass': old_asm, 'new_control': new_control,
                        'new_sass': new_asm, 'old_encoding': f'{original:032x}',
                        'new_encoding': f'{candidate:032x}'})

    metadata = []
    if args.registers != 40:
        # Both the code section header and EIATTR_REGCOUNT declare this count.
        section_info = struct.unpack_from('<I', output, section_info_offset)[0]
        assert section_info >> 24 == 40 and (section_info & 0xffffff) == symbol_index
        assert struct.unpack_from('<I', output, nvinfo_count_offset)[0] == 40
        struct.pack_into('<I', output, section_info_offset,
                         (args.registers << 24) | symbol_index)
        struct.pack_into('<I', output, nvinfo_count_offset, args.registers)
        metadata = [section_info_offset, nvinfo_count_offset]

    # Only the declared instruction slots and optional metadata fields may change.
    allowed = {offset + pc + i for pc in changes for i in range(16)}
    allowed.update(o + i for o in metadata for i in range(4))
    assert len(raw) == len(output)
    assert all(i in allowed for i, (a, b) in enumerate(zip(raw, output)) if a != b)
    args.out.write_bytes(output)
    manifest = {'kernel': KERNEL, 'pairs': args.pairs, 'registers': args.registers,
                'metadata_offsets_changed': metadata,
                'source_sha256': sha256(raw), 'result_sha256': sha256(output),
                'section_offset': offset, 'instructions': records}
    args.out.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    lines_out = []
    for r in records:
        lines_out.append(f"/*{r['pc'][2:]}*/ [{r['new_control']}] {r['new_sass']}  // was [{r['old_control']}] {r['old_sass']}")
    args.out.with_suffix('.sass').write_text('\n'.join(lines_out) + '\n')
    print(f"PASS {args.pairs} pairs: {len(records)} instruction slots; all original encodings round-trip; registers={args.registers}")


if __name__ == '__main__':
    main()
