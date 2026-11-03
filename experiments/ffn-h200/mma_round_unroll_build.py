"""Build the original store kernel with only its round-loop unroll factor changed."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--factor', type=int, required=True, choices=(1, 2, 4, 8))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    source_path = root / 'mma_dynamic_stride_grouped.cu'
    source = source_path.read_text()
    marker = '\nstruct Config {'
    assert source.count(marker) == 1
    prefix, suffix = source.split(marker, 1)
    assert prefix.count('#pragma unroll 1\n') == 2
    variant = prefix.replace('#pragma unroll 1\n', f'#pragma unroll {args.factor}\n') + marker + suffix
    args.out.mkdir(parents=True, exist_ok=True)
    cu = args.out / 'round_unroll.cu'
    cubin = args.out / 'pairs3.cubin'
    cu.write_text(variant)
    cmd = ['nvcc', '-O3', '-std=c++17', '-lineinfo', '-arch=sm_86',
           '-Xptxas=-v', '-cubin', str(cu), '-o', str(cubin)]
    result = subprocess.run(cmd, text=True, capture_output=True)
    (args.out / 'build.log').write_text(result.stdout + result.stderr)
    result.check_returncode()
    manifest = {
        'factor': args.factor,
        'source': str(source_path),
        'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
        'variant_sha256': hashlib.sha256(variant.encode()).hexdigest(),
        'cubin_sha256': hashlib.sha256(cubin.read_bytes()).hexdigest(),
        'command': cmd,
        'changed_loops': ['original direct rounds', 'original rotated rounds'],
    }
    (args.out / 'build.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'PASS factor={args.factor} cubin={cubin}')


if __name__ == '__main__':
    main()
