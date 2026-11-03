"""Verify the round loops were unrolled in the inspected sm_86 binaries."""
import argparse
import json
import re
from pathlib import Path


SYMBOL = '_Z20mma_exp_store_volumeILi1ELb{}ELi1EEvPK6__halfPfS3_Pyiiii'
GROUP = '_Z21mma_exp_store_groupedILi1ELb{}ELi16EEvPK6__halfPfS3_Pyiiii'
INSTRUCTION = re.compile(r'/\*([0-9a-f]+)\*/\s*(?:(@!?[PU0-9]+)\s+)?'
                         r'([A-Z][A-Z0-9_.]*)\s+(.*?);')
ENCODED = re.compile(r'/\*([0-9a-f]+)\*/.*?;\s*/\*\s*(0x[0-9a-f]+)\s*\*/'
                     r'\s*/\*\s*(0x[0-9a-f]+)\s*\*/')


def function(text, symbol):
    marker = 'Function : ' + symbol
    start = text.index(marker)
    end = text.find('Function : ', start + len(marker))
    return text[start:end if end >= 0 else None]


def loops(section):
    ins = []
    for line in section.splitlines():
        m = INSTRUCTION.search(line)
        if m:
            ins.append((int(m[1], 16), m[3], m[4]))
    result = []
    for pc, op, operands in ins:
        target = re.match(r'0x([0-9a-f]+)', operands) if op == 'BRA' else None
        if target and int(target[1], 16) < pc:
            start = int(target[1], 16)
            body = [(p, o, a) for p, o, a in ins if start <= p <= pc]
            result.append({'start': hex(start), 'branch': hex(pc), 'instructions': len(body),
                           'mma': sum(o.startswith('HMMA') for _, o, _ in body),
                           'exp': sum(o.startswith('MUFU') for _, o, _ in body),
                           'store': sum(o.startswith('STG') for _, o, _ in body)})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path, help='experiment root containing u1/u2/u4/u8')
    parser.add_argument('--baseline-sass', type=Path, required=True)
    args = parser.parse_args()
    baseline = args.baseline_sass.read_text()
    one = (args.directory / 'u1' / 'disassembly.sass').read_text()
    for name in [SYMBOL.format('0'), SYMBOL.format('1'), GROUP.format('0'), GROUP.format('1')]:
        old = ENCODED.findall(function(baseline, name))
        new = ENCODED.findall(function(one, name))
        assert old and old == new, f'unroll-1 machine code changed: {name}'
    print('PASS: unroll-1 machine code matches original direct/rotated and 16-group kernels')
    results = []
    for factor in (1, 2, 4, 8):
        text = (args.directory / f'u{factor}' / 'disassembly.sass').read_text()
        for mode, rotated in [('direct', '0'), ('rotated', '1')]:
            loop = max(loops(function(text, SYMBOL.format(rotated))), key=lambda x: x['store'])
            assert loop['mma'] == 2 * factor and loop['exp'] == 4 * factor
            assert loop['store'] == 16 * factor
            results.append({'factor': factor, 'mode': mode, **loop})
            print('factor', factor, mode, loop)
    (args.directory / 'sass-analysis.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
