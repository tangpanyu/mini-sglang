#!/usr/bin/env python3
"""Compile static fixtures and verify import/report generation. Never launch a GPU kernel."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from importer import build_report, cuda_tool, inspect_binary, run, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name('kernels.cu')
    cases = [
        ('fixture.cubin', ['-lineinfo', '-cubin', '-arch=sm_86']),
        ('no-lines.cubin', ['-cubin', '-arch=sm_86']),
        ('two-arch.so', ['-lineinfo', '-shared', '-Xcompiler', '-fPIC',
                         '-gencode', 'arch=compute_86,code=[sm_86,compute_86]',
                         '-gencode', 'arch=compute_90a,code=[sm_90a,compute_90a]']),
    ]
    results = []
    for name, flags in cases:
        command = [cuda_tool('nvcc'), '-O3', *flags, str(source), '-o', str(root / name)]
        print(f'Compile/import: {name}', flush=True)
        run(command)
        save_json(root / f'{name}.command.json', command)
        project = inspect_binary(root / name, root / 'workspace')
        expected = {'sm_86', 'sm_90a'} if name == 'two-arch.so' else {'sm_86'}
        assert {image['arch'] for image in project['images']} == expected
        for image in project['images']:
            assert {k['name'] for k in image['kernels']} == {'branch_sum', 'vector_add'}
            kernel = next(k for k in image['kernels'] if k['name'] == 'branch_sum')
            report = build_report(root / 'workspace', project['id'], image['id'], kernel['index'], roots=[source.parent])
            assert report['stats']['blocks'] > 1
            assert report['stats']['embedded_sources'] == (0 if name == 'no-lines.cubin' else 1)
            if name == 'no-lines.cubin':
                assert not report['ptx_available']
            else:
                assert report['ptx_available']
            results.append(dict(binary=name, project=project['id'], report=report))
    save_json(root / 'backend-validation.json', results)
    print(f'PASS: {len(results)} reports; no GPU execution. {root}', flush=True)


if __name__ == '__main__':
    main()
