"""Pin and audit the BF16 SwiGLU build before reusing the descriptor schedule."""
import argparse
import collections
import copy
import json
import re
import shutil
import subprocess
from pathlib import Path

from patch_v10_scale_sass import elf_sections, sha
from patch_kstage_sass import parse
from patch_kstage_v16_schedule import patch, consumer_register_check
from prepare_kstage_align import kernel_sections

SOURCE_SHA = 'd973bce780f2648baf8dc1ab36d201d168df10af7026b5677a1fa6ecad8e5034'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True, help='Validated v16 descriptor package')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    raw = args.source.read_bytes()
    assert sha(raw) == SOURCE_SHA
    current = kernel_sections(args.source)
    old = kernel_sections(args.baseline/'libgemm_kstage_original.so')
    assert len(current) == 38 and len(old) == 36
    assert all(current[k] == v for k, v in old.items())
    function = next(k.removeprefix('.text.') for k in current if 'ILi2ELi3ELb0ELi15E' in k)
    sections = [(m.start()+s[4], s[5]) for m in re.finditer(b'\x7fELF', raw) if m.start()
                for n, s in elf_sections(raw, m.start()) if n == '.text.'+function]
    assert len(sections) == 1
    start, size = sections[0]
    text = subprocess.check_output(['cuobjdump', '--dump-sass', '--function', function, str(args.source)], text=True)
    ops = parse(text)
    assert not any(o.startswith(('LDL', 'STL')) for o in ops.values())
    reachable = consumer_register_check(ops, exit_pc=0x8600)
    q = [pc for pc, op in ops.items() if op.startswith('QGMMA')]
    assert len(q) == 16 and all('gdesc[UR20]' in ops[pc] for pc in q)
    windows = []
    for i in range(0, 16, 4):
        group = q[i:i+4]
        wait = next(pc for pc, op in ops.items() if pc > group[-1] and op.startswith('WARPGROUP.DEPBAR'))
        prior = next(pc for pc, op in reversed(list(ops.items())) if pc < group[0] and op.startswith('WARPGROUP.ARRIVE'))
        fmul = [pc for pc, op in ops.items() if group[-1] < pc < wait and op.startswith('FMUL ')]
        assert len(fmul) == 2
        windows.append(dict(qgmma_pcs=list(map(hex, group)), q4_pc=hex(group[-1]), wait_pc=hex(wait),
                            fmul_pcs=list(map(hex, fmul)), descriptor_registers=['UR20']*4,
                            scale_loads=[dict(pc=hex(pc), sass=op) for pc, op in ops.items()
                                         if prior < pc < wait and op.startswith('LDS')]))
    record = dict(label='fused_swiglu_compiler', chunks=2, stages=3, output_mode=15,
                  function=function, scale_windows=windows, instructions=[], control_edits=[])
    patched, mapping, controls, waves, renames, changes = patch(raw, start, ops, record, True, False, descriptor_base=20)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'libgemm_kstage_original.so').write_bytes(raw)
    (args.out/'libgemm_kstage.so').write_bytes(patched)
    (args.out/'compiler.sass').write_text(text)
    text = subprocess.check_output(['cuobjdump', '--dump-sass', '--function', function, str(args.out/'libgemm_kstage.so')], text=True)
    after = parse(text); expected = {int(x['to_pc'], 16): x['sass'] for x in mapping}
    assert all(after[pc] == expected.get(pc, op) for pc, op in ops.items())
    assert collections.Counter(o.split()[0] for o in ops.values()) == collections.Counter(o.split()[0] for o in after.values())
    (args.out/'descriptor.sass').write_text(text)
    record['verified_sass'] = [dict(pc=hex(pc), sass=op) for pc, op in ops.items()]
    modified = copy.deepcopy(record)
    modified.update(label='fused_swiglu_desc', instructions=mapping, control_edits=controls,
                    scale_windows=waves, register_renames=renames, changed_bytes=changes,
                    verified_sass=[dict(pc=hex(pc), sass=op) for pc, op in after.items()])
    baseline = args.baseline/'libgemm_kstage_desc_pipeline.so'
    old_manifest = json.loads((args.baseline/'patch.json').read_text())
    assert sha(baseline.read_bytes()) == old_manifest['libraries'][baseline.name]
    shutil.copy2(baseline, args.out/'libgemm_kstage_split.so')
    for name in ('gemm_kstage.cu', 'gemm_kstage.h', 'tile_order.h', 'build.json', 'resources.txt', 'compile.log'):
        shutil.copy2(args.source.parent/name, args.out/name)
    manifest = dict(source_sha256=SOURCE_SHA, result_sha256=sha(patched), source_compile_path=str(args.source.parent.resolve()),
                    libraries={p.name: sha(p.read_bytes()) for p in args.out.glob('*.so')}, kernels=[record, modified],
                    baseline_source_compile_path=old_manifest['source_compile_path'],
                    old_36_kernel_texts_identical=True, only_full_k_fused_kernel_patched=True,
                    consumer_cfg_instructions_checked=reachable, lineinfo_note='Original tables; use SASS/PC mapping')
    (args.out/'patch.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({'libraries': manifest['libraries'], 'changed_bytes': changes, 'waves': waves}, indent=2))


if __name__ == '__main__':
    main()
