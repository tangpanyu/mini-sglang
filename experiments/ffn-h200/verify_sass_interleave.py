"""Check the two local exp schedules differ only in exp placement."""
import json
import sys
from pathlib import Path


EXP_PC = {
    0xaa0, 0xab0, 0xac0, 0xad0, 0xaf0, 0xb00, 0xb10, 0xb20,
    0xb30, 0xb40, 0xb50, 0xb60, 0xb70, 0xb80, 0xb90, 0xba0,
    0xbd0, 0xbe0, 0xc00, 0xc20,
}


def program(path):
    data = json.loads(Path(path).read_text())
    records = sorted(data['instructions'], key=lambda r: int(r['to_pc'], 16))
    exp = [(r['from_pc'], r['new']) for r in records if int(r['from_pc'], 16) in EXP_PC]
    other = [(r['from_pc'], r['new']) for r in records if int(r['from_pc'], 16) not in EXP_PC]
    stores = [int(r['to_pc'], 16) for r in records if 'STG.E.128' in r['new']]
    exp_pos = [int(r['to_pc'], 16) for r in records if int(r['from_pc'], 16) in EXP_PC]
    assert len(exp) == len(EXP_PC) and len(stores) == 16
    return data, exp, other, exp_pos, stores


def main():
    if len(sys.argv) != 3:
        raise SystemExit(f'Usage: {sys.argv[0]} interleaved.json late.json')
    early, late = program(sys.argv[1]), program(sys.argv[2])
    assert early[0]['source_sha256'] == late[0]['source_sha256']
    assert early[0]['registers'] == late[0]['registers'] == 78
    assert early[1:3] == late[1:3], 'instruction, control, or relative order differs'
    assert min(early[3]) < max(early[4]) < max(early[3])
    assert min(late[3]) > max(late[4])
    print('PASS: exp and other instructions keep the same operands, control fields and order within each group')
    print('PASS: exp is interleaved in one version and after all 16 stores in the other; both use 78 registers')


if __name__ == '__main__':
    main()
