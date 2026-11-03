"""Move next-round MMA instructions into the existing sm_86 store sequence.

Input is the tested three-address-register cubin from mma_sass_address_patch.py.
Only a single linear, branch-free region is permuted; branch targets and code
size stay fixed. Extra registers are declared in both cubin metadata fields.
CuAssembler provenance and license are in third_party/cuassembler/.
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

from mma_sass_address_patch import DESC_BIT, KERNEL, SECTION, parse_kernel, read_barrier, wait_for


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cubin', required=True, type=Path)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--cuasm', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--trim-delay', action='store_true')
    p.add_argument('--both', action='store_true', help='also move B MMA into the store sequence')
    p.add_argument('--b-after', type=lambda x: int(x, 0), default=0x830,
                   help='original instruction after which to insert B MMA')
    p.add_argument('--compact-setup', action='store_true',
                   help='place the independent A and B setup FMULs closer together')
    p.add_argument('--many-addresses', action='store_true',
                   help='precompute separate runtime-stride address pairs for all 16 stores')
    p.add_argument('--spread-predicates', action='store_true',
                   help='use seven predicates and schedule them before their stores')
    p.add_argument('--precompute-exp', action='store_true',
                   help='schedule A exp operations between old-C stores')
    p.add_argument('--late-exp', action='store_true',
                   help='control: keep the same A/B and addresses, but schedule exp after the last store')
    p.add_argument('--compact-exp', action='store_true',
                   help='reduce fixed stalls where other instructions now separate dependent exp operations')
    p.add_argument('--final-gap', type=int, choices=(2, 3, 4), default=4,
                   help='stall after last A scaling FMUL before the FSETP consumers')
    p.add_argument('--predicate-stall', type=int, choices=(1, 2, 3, 4, 5), default=1,
                   help='stall after each moved store predicate setup')
    p.add_argument('--loop-predicate-stall', type=int, choices=range(1, 16), default=12,
                   help='stall for loop-exit predicate after rescheduling')
    args = p.parse_args()
    if args.many_addresses and not args.both:
        p.error('--many-addresses currently requires --both')
    if args.spread_predicates and not args.many_addresses:
        p.error('--spread-predicates requires --many-addresses')
    if args.precompute_exp and (not args.many_addresses or args.spread_predicates):
        p.error('--precompute-exp requires --many-addresses without --spread-predicates')
    if args.compact_exp and not args.precompute_exp:
        p.error('--compact-exp requires --precompute-exp')
    if args.late_exp and not args.precompute_exp:
        p.error('--late-exp requires --precompute-exp')

    raw = args.cubin.read_bytes()
    manifest = json.loads(args.manifest.read_text())
    assert manifest['pairs'] == 3 and manifest['registers'] == 42
    assert hashlib.sha256(raw).hexdigest() == manifest['result_sha256']
    source = parse_kernel(args.cuasm)
    for item in manifest['instructions']:
        source[int(item['pc'], 16)] = item['new_control'], item['new_sass']

    with args.cubin.open('rb') as f:
        elf = ELFFile(f)
        section = elf.get_section_by_name(SECTION)
        offset, code = int(section.header.sh_offset), section.data()
        section_idx = next(i for i, x in enumerate(elf.iter_sections()) if x.name == SECTION)
        shinfo = int(elf.header.e_shoff) + section_idx * int(elf.header.e_shentsize) + 44
        symbols = elf.get_section_by_name('.symtab')
        symidx = next(i for i, x in enumerate(symbols.iter_symbols()) if x.name == KERNEL)
        nvinfo = elf.get_section_by_name('.nv.info')
        attr = struct.pack('<HHII', 0x2f04, 8, symidx, 42)
        assert nvinfo.data().count(attr) == 1
        nvcount = int(nvinfo.header.sh_offset) + nvinfo.data().index(attr) + 8

    # The per-loop output C remains in R16..R19 until the last store.  Give A
    # a private accumulator R40..R43 so its MMA can be submitted earlier.
    changes = {
        0x9e0: ('FMUL R20, R27, 0.000244140625;', 'FMUL R40, R27, 0.000244140625;'),
        0x9f0: ('IMAD.MOV.U32 R21, RZ, RZ, R20;', 'IMAD.MOV.U32 R41, RZ, RZ, R40;'),
        0xa10: ('MOV R22, R20;', 'MOV R42, R40;'),
        0xa20: ('IMAD.MOV.U32 R23, RZ, RZ, R20;', 'IMAD.MOV.U32 R43, RZ, RZ, R40;'),
        0xa40: ('HMMA.16816.F32 R20, R8, R4, R20;', 'HMMA.16816.F32 R40, R8, R4, R40;'),
        0xaa0: ('FMUL R20, R20, 1.4426950216293334961;', 'FMUL R20, R40, 1.4426950216293334961;'),
        0xab0: ('FMUL R21, R21, 1.4426950216293334961;', 'FMUL R21, R41, 1.4426950216293334961;'),
        0xac0: ('FMUL R22, R22, 1.4426950216293334961;', 'FMUL R22, R42, 1.4426950216293334961;'),
        0xad0: ('FMUL R23, R23, 1.4426950216293334961;', 'FMUL R23, R43, 1.4426950216293334961;'),
    }
    if args.both:
        changes.update({
            0xa50: ('FMUL R16, R27, 0.0001220703125;', 'FMUL R44, R27, 0.0001220703125;'),
            0xa60: ('IMAD.MOV.U32 R18, RZ, RZ, R16;', 'IMAD.MOV.U32 R46, RZ, RZ, R44;'),
            # Original reuse hint was for adjacent reads of R16.  Those reads
            # are no longer adjacent after reordering, so drop the hint.
            0xa70: ('MOV R17, R16.reuse;', 'MOV R45, R44;'),
            0xa80: ('MOV R19, R16;', 'MOV R47, R44;'),
            0xae0: ('HMMA.16816.F32 R16, R12, R6, R16;', 'HMMA.16816.F32 R44, R12, R6, R44;'),
            0xbc0: ('FADD R16, R20, R16;', 'FADD R16, R20, R44;'),
            0xbf0: ('FADD R17, R36, R17;', 'FADD R17, R36, R45;'),
            0xc10: ('FADD R18, R27, R18;', 'FADD R18, R27, R46;'),
            0xc30: ('FADD R19, R37, R19;', 'FADD R19, R37, R47;'),
        })
    store_pc = {0: 0x710, 1: 0x760,
                **{copy: 0x7a0 + (copy - 2) * 0x30 for copy in range(2, 14)},
                14: 0x9d0, 15: 0xa30}
    address_pc = {**{copy: 0x790 + (copy - 2) * 0x30 for copy in range(2, 14)},
                  14: 0x9c0, 15: 0xa00}
    pred_pc = {3: 0x740, 4: 0x770,
               **{copy: 0x7b0 + (copy - 5) * 0x30 for copy in range(5, 16)}}
    pred_for_copy = (2, 0, 1, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1)
    if args.many_addresses:
        for copy, pc in address_pc.items():
            control, old = source[pc]
            assert old.startswith('IMAD.WIDE ')
            changes[pc] = (old, f'IMAD.WIDE R{48 + 2 * (copy - 2)}, R22, {copy * 4:#x}, R36;')
        for copy, pc in store_pc.items():
            control, old = source[pc]
            assert 'STG.E.128' in old and old.endswith(', R16;')
            target = 36 if copy == 0 else 20 if copy == 1 else 48 + 2 * (copy - 2)
            new = re.sub(r'\[R\d+\.64\]', f'[R{target}.64]', old)
            if args.spread_predicates:
                new = re.sub(r'@P\d', f'@P{pred_for_copy[copy]}', new)
            assert new != old or copy in (0, 1)
            changes[pc] = (old, new)
    if args.spread_predicates:
        for copy, pc in pred_pc.items():
            old = source[pc][1]
            assert old.startswith('ISETP.GT.U32.AND P')
            new = re.sub(r'^(ISETP\.GT\.U32\.AND )P\d',
                         rf'\g<1>P{pred_for_copy[copy]}', old)
            changes[pc] = (old, new)
    exp_pc = (0xaa0, 0xab0, 0xac0, 0xad0,
              0xaf0, 0xb00, 0xb10, 0xb20,
              0xb30, 0xb40, 0xb50, 0xb60, 0xb70, 0xb80, 0xb90,
              0xba0, 0xbd0, 0xbe0, 0xc00, 0xc20)
    if args.precompute_exp:
        exp_new = (
            'FMUL R40, R40, 1.4426950216293334961;',
            'FMUL R41, R41, 1.4426950216293334961;',
            'FMUL R42, R42, 1.4426950216293334961;',
            'FMUL R43, R43, 1.4426950216293334961;',
            'FSETP.GEU.AND P3, PT, R40, -126, PT;',
            'FSETP.GEU.AND P4, PT, R41, -126, PT;',
            'FSETP.GEU.AND P5, PT, R42, -126, PT;',
            'FSETP.GEU.AND P6, PT, R43, -126, PT;',
            '@!P3 FMUL R40, R40, 0.5;',
            '@!P4 FMUL R41, R41, 0.5;',
            '@!P5 FMUL R42, R42, 0.5;',
            'MUFU.EX2 R40, R40;',
            '@!P6 FMUL R43, R43, 0.5;',
            'MUFU.EX2 R41, R41;',
            'MUFU.EX2 R42, R42;',
            '@!P3 FMUL R40, R40, R40;',
            'MUFU.EX2 R43, R43;',
            '@!P4 FMUL R41, R41, R41;',
            '@!P5 FMUL R42, R42, R42;',
            '@!P6 FMUL R43, R43, R43;',
        )
        for pc, new in zip(exp_pc, exp_new):
            changes[pc] = (source[pc][1], new)
        for pc, new in {
            0xbc0: 'FADD R16, R40, R44;', 0xbf0: 'FADD R17, R41, R45;',
            0xc10: 'FADD R18, R42, R46;', 0xc30: 'FADD R19, R43, R47;',
        }.items():
            changes[pc] = (source[pc][1], new)
    for pc, (old, _) in changes.items():
        assert source[pc][1] == old, (hex(pc), source[pc][1])

    moved = {0x9e0, 0x9f0, 0xa10, 0xa20, 0xa40}
    start, end = 0x770, 0xa40
    # Keep the arithmetic moves separated by existing independent instructions.
    insert_after = {0x770: [0x9f0], 0x780: [0xa10], 0x790: [0xa20], 0x7d0: [0xa40]}
    sequence = [0x9e0]
    if args.both:
        moved.update((0xa50, 0xa60, 0xa70, 0xa80, 0xae0))
        end = 0xae0
        sequence.append(0xa50)
        insert_after[0x770].append(0xa60)
        insert_after[0x780].append(0xa70)
        insert_after[0x790].append(0xa80)
        assert 0x7e0 <= args.b_after <= 0x9d0 and args.b_after % 16 == 0
        insert_after.setdefault(args.b_after, []).append(0xae0)
    if args.many_addresses:
        # Hoist all independent address calculations after the base and stride
        # have been prepared, keeping every store/predicate in original order.
        start = 0x740
        moved.update(address_pc.values())
        sequence = list(address_pc.values())
        insert_after = {0x760: [0x9e0, 0xa50], 0x770: [0x9f0, 0xa60],
                        0x780: [0xa10, 0xa70], 0x7a0: [0xa20, 0xa80],
                        0x830: [0xa40]}
        assert args.b_after not in moved
        insert_after.setdefault(args.b_after, []).append(0xae0)
    if args.spread_predicates:
        # Prepare five predicates while their previous owners have finished;
        # each remaining predicate is reset after its last earlier store.
        moved.update(pred_pc.values())
        sequence = list(address_pc.values()) + [pred_pc[c] for c in (3, 4, 5, 6, 9)]
        insert_after = {
            store_pc[1]: [pred_pc[7], 0x9e0, 0xa50],
            store_pc[2]: [pred_pc[8], 0x9f0, 0xa60],
            store_pc[3]: [pred_pc[10], 0xa10, 0xa70],
            store_pc[4]: [pred_pc[11], 0xa20, 0xa80],
            store_pc[5]: [pred_pc[12]],
            store_pc[6]: [pred_pc[13]],
            store_pc[7]: [pred_pc[14], 0xa40],
            store_pc[8]: [pred_pc[15]],
        }
        assert args.b_after not in moved
        insert_after.setdefault(args.b_after, []).append(0xae0)
    if args.precompute_exp:
        end = 0xc30
        moved.update(exp_pc)
        addr = list(address_pc.values())
        # Leave extra time for I2FP R27 before using it as the MMA seed.
        sequence = (addr[:4] + [0x9e0, 0xa50] + addr[4:6] + [0x9f0, 0xa60] +
                    addr[6:8] + [0xa10, 0xa70] + addr[8:10] + [0xa20, 0xa80] +
                    addr[10:] + [0xa40])
        if args.late_exp:
            insert_after = {0xa30: list(exp_pc)}
        else:
            anchors = (0x830, 0x840, 0x860, 0x870, 0x890, 0x8a0, 0x8c0, 0x8d0,
                       0x8f0, 0x900, 0x920, 0x930, 0x950, 0x960, 0x980, 0x990,
                       0x9b0, 0x9d0, 0xa30)
            insert_after = {pc: [op] for pc, op in zip(anchors, exp_pc)}
            insert_after[0xa30].append(exp_pc[-1])
        assert args.b_after not in moved
        insert_after.setdefault(args.b_after, []).append(0xae0)
    for pc in range(start, end + 16, 16):
        if pc not in moved:
            sequence.append(pc)
            if pc in insert_after:
                sequence.extend(insert_after[pc])
    assert len(sequence) == (end - start) // 16 + 1
    assert len(sequence) == len(set(sequence))
    assert set(sequence) == set(range(start, end + 16, 16))
    assert all(not any(op in source[pc][1] for op in ('BRA', 'CALL', 'JMP')) for pc in sequence)

    repo = CuInsAssemblerRepos(arch='sm_86')
    repo.setToDefaultInsAsmDict()
    arch = CuSMVersion(86)

    def encode(pc, control, asm, descriptor_from):
        opcode = repo.assemble(pc, asm)
        result = int.from_bytes(arch.mergeCtrlCodes([opcode], [CuControlCode.encode(control)]), 'little')
        if 'STG.E.128' in asm:
            result = (result & ~DESC_BIT) | (descriptor_from & DESC_BIT)
        return result

    output = bytearray(raw)
    records = []
    work = [(start + 16 * i, pc) for i, pc in enumerate(sequence)]
    if args.many_addresses:
        work.append((0x710, 0x710))
    work.extend((pc, pc) for pc in range(0xaa0, 0xae0, 16) if pc > end)
    if args.trim_delay:
        work.extend((pc, pc) for pc in (0xa80, 0xa90) if pc > end)
    if args.precompute_exp:
        pass  # all affected instructions are inside the permuted range
    elif args.both and not args.many_addresses:
        work.extend((pc, pc) for pc in (0xb60, 0xbc0, 0xbf0, 0xc10, 0xc30))
    elif args.many_addresses:
        work.extend((pc, pc) for pc in (0xbc0, 0xbf0, 0xc10, 0xc30))
    touched = set()
    for dst, src in work:
        control, asm = source[src]
        original = int.from_bytes(code[src:src + 16], 'little')
        assert encode(src, control, asm, original) == original, f'bad source encoding {src:#x}'
        new_control, new_asm = control, changes.get(src, (None, asm))[1]
        if src == 0x9e0 or (args.both and src == 0xa50):
            # The new destinations were unused; the old B0 protected the
            # registers previously overwritten by these two FMULs.
            new_control = wait_for(control, set())
            if args.both and args.compact_setup:
                fields = new_control.split(':')
                fields[-1] = 'S01'
                new_control = ':'.join(fields)
        if src == 0xa00 and not args.many_addresses:
            # Drain that old R20 store before reusing slot 0 at the final STG.
            new_control = wait_for(control, {0, 1})
        if args.both and not args.many_addresses and src == 0xb60:
            # Drain the final C store before reusing scoreboard 0 for MUFU.
            new_control = wait_for(control, {0})
        if args.both and src == 0xad0:
            # Moving B HMMA out of the tail removed an instruction that used
            # to separate A's four FMULs from their FSETP consumers. Restore
            # the fixed-latency gap before the first predicate reads R20.
            fields = new_control.split(':')
            fields[-1] = f'S{args.final_gap:02d}'
            new_control = ':'.join(fields)
        if args.many_addresses and src in address_pc.values():
            # No address pair is reused for a different copy in this loop.
            new_control = wait_for(control, set())
            fields = new_control.split(':')
            fields[-1] = 'S01'
            new_control = ':'.join(fields)
        if args.many_addresses and src in store_pc.values():
            copy = next(k for k, v in store_pc.items() if v == src)
            new_control = read_barrier(new_control, copy % 3)
        if args.many_addresses and asm.startswith('ISETP.'):
            fields = new_control.split(':')
            stall = args.predicate_stall
            if args.precompute_exp and src in (0x740, 0x770, 0x7b0, 0x7e0):
                # The first store predicates have little independent work
                # before their consumers; preserve the verified gap.
                stall = max(stall, 4)
            fields[-1] = f'S{stall:02d}'
            new_control = ':'.join(fields)
        if args.many_addresses and not args.precompute_exp and src == 0xaa0:
            # Drain all source-register reads before any old address or C
            # register is reused and before scoreboard 0 is assigned to MUFU.
            new_control = wait_for(new_control, {0, 1, 2})
        if args.precompute_exp and src in (0xb60, 0xb80, 0xb90, 0xbd0):
            fields = new_control.split(':')
            fields[2] = 'W' + str({0xb60: 3, 0xb80: 4, 0xb90: 5, 0xbd0: 3}[src])
            new_control = ':'.join(fields)
        if args.precompute_exp and src in (0xba0, 0xbe0, 0xc00, 0xc20):
            new_control = wait_for(new_control, {{0xba0: 3, 0xbe0: 4, 0xc00: 5, 0xc20: 3}[src]})
        if args.precompute_exp and src == 0xbc0:
            new_control = wait_for(new_control, {0, 1, 2})
        if args.precompute_exp and src == 0xbb0:
            # This predicate now sits much closer to the back-edge branch.
            fields = new_control.split(':')
            fields[-1] = f'S{args.loop_predicate_stall:02d}'
            new_control = ':'.join(fields)
        if args.compact_exp and src in (0xaf0, 0xb00, 0xb10, 0xb20, 0xb30, 0xb40,
                                        0xb50, 0xb70, 0xb80, 0xbe0, 0xc00, 0xc20):
            fields = new_control.split(':')
            fields[-1] = 'S03' if src == 0xb80 else 'S01'
            new_control = ':'.join(fields)
        if args.trim_delay and src in (0xa80, 0xa90):
            fields = new_control.split(':')
            fields[-1] = 'S01'
            new_control = ':'.join(fields)
        candidate = encode(dst, new_control, new_asm, original)
        output[offset + dst:offset + dst + 16] = candidate.to_bytes(16, 'little')
        assert dst not in touched
        touched.add(dst)
        records.append({'from_pc': f'0x{src:04x}', 'to_pc': f'0x{dst:04x}',
                        'old': f'[{control}] {asm}', 'new': f'[{new_control}] {new_asm}',
                        'old_encoding': f'{original:032x}', 'new_encoding': f'{candidate:032x}'})

    assert struct.unpack_from('<I', output, shinfo)[0] == (42 << 24) | symidx
    assert struct.unpack_from('<I', output, nvcount)[0] == 42
    registers = 78 if args.many_addresses else 50 if args.both else 46
    struct.pack_into('<I', output, shinfo, (registers << 24) | symidx)
    struct.pack_into('<I', output, nvcount, registers)
    allowed = {offset + pc + b for pc in touched for b in range(16)}
    allowed.update(o + b for o in (shinfo, nvcount) for b in range(4))
    assert all(i in allowed for i, (a, b) in enumerate(zip(raw, output)) if a != b)
    args.out.write_bytes(output)
    result = {'kernel': KERNEL, 'mode': 'AB_early' if args.both else 'A_early', 'trim_delay': args.trim_delay,
              'b_after': f'{args.b_after:#x}' if args.both else None,
              'compact_setup': args.compact_setup, 'final_gap': args.final_gap,
              'many_addresses': args.many_addresses,
              'spread_predicates': args.spread_predicates,
              'precompute_exp': args.precompute_exp,
              'late_exp': args.late_exp,
              'compact_exp': args.compact_exp,
              'loop_predicate_stall': args.loop_predicate_stall,
              'predicate_stall': args.predicate_stall,
              'registers': registers, 'source_sha256': hashlib.sha256(raw).hexdigest(),
              'result_sha256': hashlib.sha256(output).hexdigest(), 'instructions': records}
    args.out.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
    args.out.with_suffix('.sass').write_text('\n'.join(
        f"/*{r['to_pc'][2:]}*/ {r['new']}  // from {r['from_pc']}: {r['old']}" for r in records) + '\n')
    print(f"PASS reordered {len(sequence)} instruction slots, registers={registers}, both={args.both}, trim_delay={args.trim_delay}")


if __name__ == '__main__':
    main()
