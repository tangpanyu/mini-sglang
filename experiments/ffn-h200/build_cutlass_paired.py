"""Build the M128/M256 Hopper paired SwiGLU variants without a GPU."""
import argparse
import ctypes
import hashlib
import json
import re
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PINNED_CUTLASS = '91843b71d90737e0a9b86f7d9df213cff5a3526f'
OVERRIDE = HERE / 'cutlass_overrides/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(tile_m, args, commit, nvcc_version):
    out = ROOT / 'artifacts/ffn-h200/builds' / f'cutlass-paired-swiglu-m{tile_m}-{args.tag}'
    out.mkdir(parents=True, exist_ok=False)
    library = out / 'libcutlass_paired.so'
    source = HERE / 'cutlass_paired_swiglu.cu'
    command = [str(args.nvcc), '-std=c++17', '--expt-relaxed-constexpr', '-O3', '-lineinfo',
        '-arch=sm_90a', f'-DPAIRED_TILE_M={tile_m}', '-Xcompiler=-fPIC', '-Xptxas=-v,-warn-spills',
        '-I' + str(HERE/'cutlass_overrides'), '-I' + str(args.cutlass/'include'),
        '-I' + str(args.cutlass/'tools/util/include'), '--shared', str(source), '-lcuda', '-o', str(library)]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
    (out/'build.log').write_text(result.stdout)
    result.check_returncode()
    spill_pairs = re.findall(r'(\d+) bytes spill stores, (\d+) bytes spill loads', result.stdout)
    assert len(spill_pairs) >= 2 and all(int(a) == int(b) == 0 for a, b in spill_pairs), spill_pairs
    lib = ctypes.CDLL(str(library))
    assert lib.cutlass_paired_check_layout() == 0
    resources = {('tma' if mode else 'direct'): {'tile_m': lib.cutlass_paired_info(2, mode),
        'stages': lib.cutlass_paired_info(0, mode), 'shared_bytes': lib.cutlass_paired_info(1, mode)}
        for mode in (0, 1)}
    assert all(v['tile_m'] == tile_m for v in resources.values())
    meta = {'returncode': 0, 'cutlass_commit': commit, 'nvcc': nvcc_version, 'command': command,
        'sha256': sha(library), 'source_sha256': sha(source), 'override_sha256': sha(OVERRIDE),
        'override_scope': 'SM90 N128/N64 scale-copy single lane after racecheck WAW',
        'layout_check': 'pass for every math thread and multiple N/K scale offsets',
        'resources': resources, 'spill_bytes': 0}
    (out/'build.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(tile_m, resources, library, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', required=True, help='New build tag, e.g. v5; existing results are never overwritten')
    parser.add_argument('--cutlass', type=Path, default=Path('/home/tpy/reps/cutlass'))
    parser.add_argument('--nvcc', type=Path, default=Path('/usr/local/cuda/bin/nvcc'))
    args = parser.parse_args()
    assert re.fullmatch(r'[a-z0-9-]+', args.tag)
    commit = subprocess.check_output(['git', '-C', str(args.cutlass), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != PINNED_CUTLASS:
        raise RuntimeError(f'Expected CUTLASS {PINNED_CUTLASS}, got {commit}')
    for extra in ([], ['--cached']):
        check = subprocess.run(['git', '-C', str(args.cutlass), 'diff', '--quiet', *extra,
                                '--', 'include', 'tools/util/include'])
        if check.returncode:
            raise RuntimeError('CUTLASS include headers have local modifications')
    version = subprocess.check_output([str(args.nvcc), '--version'], text=True).strip()
    for m in (128, 256):
        build(m, args, commit, version)


if __name__ == '__main__':
    main()
