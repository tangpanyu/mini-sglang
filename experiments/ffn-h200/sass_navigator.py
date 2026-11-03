#!/usr/bin/env python3
"""Offline SM90 SASS navigator using nvdisasm's basic-block CFG; no GPU work.

Example (the function index is the ELF symbol index from readelf -Ws):
    python sass_navigator.py kernel.cubin --function-index 47 \
        --output /tmp/ffn-sass --title 'FFN v3'

Open OUTPUT/index.html in a browser. The output also preserves the original
SASS, NVIDIA's DOT graph, a JSON index, and a block-annotated text listing.
Use --source-map for embedded source snapshots and --ptx for same-build PTX
extracted with cuobjdump; the latter is checked against the cubin's PTX text.
Optional notes JSON contains intro/far_jump strings, bookmarks with address
and title, and blocks mapping hex start addresses to short explanations.
"""
import argparse
import hashlib
import html
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from sass_correlation import correlate


def extract(sass, dot):
    instructions, source = {}, None
    for line in sass.splitlines():
        m = re.search(r'//## File "(.*?)", line (\d+)', line)
        if m:
            source = [m[1], int(m[2])]
        m = re.match(r'\s*/\*([0-9a-f]+)\*/\s*(.*?)\s*;', line)
        if m:
            pc, text = int(m[1], 16), m[2].strip()
            assert pc not in instructions, 'Select one function: duplicate offset'
            fields = text.split()
            pred = fields.pop(0) if fields[0].startswith('@') else ''
            instructions[pc] = dict(pc=pc, text=text, pred=pred, op=fields[0], source=source)
    # Interpret nvdisasm output, not a homemade CFG. NVIDIA resolves BSYNC and
    # other indirect control-flow targets. Preserve its nodes and edges exactly.
    nodes = re.findall(r'^"([^"\n]+)"\s*\n\[label="((?:[^"\\]|\\.)*)"\]', dot, re.M)
    edges = re.findall(r'^"([^"]+)":([^ ]+) -> "([^"]+)":([^ ]+) \[([^\]]+)\];', dot, re.M)
    blocks, used = [], set()
    for name, text in nodes:
        offsets = [int(x, 16) for x in re.findall(r'(?:^|\\l|>)([0-9a-f]+):', text)]
        assert offsets and not used.intersection(offsets), name
        used.update(offsets)
        code = [instructions[x] for x in offsets]
        ops = Counter(i['op'].split('.')[0] for i in code)
        tags = []
        if any(x.endswith('GMMA') for x in ops): tags.append('WGMMA')
        if any('TRYWAIT' in i['op'] or 'NANOSLEEP' in i['op'] for i in code): tags.append('等待检查')
        if 'UTMALDG' in ops: tags.append('TMA 加载')
        if 'EXIT' in ops: tags.append('线程退出')
        if 'BSYNC' in ops or 'BSSY' in ops: tags.append('控制流汇合')
        blocks.append(dict(id=f'b_{offsets[0]:06x}', label=name, start=offsets[0], end=offsets[-1],
                           code=code, ops=dict(ops), tags=tags, predecessors=[], successors=[]))
    blocks.sort(key=lambda b: b['start'])
    labels = {b['label']: b for b in blocks}
    for src, port, dst, dst_port, attrs in edges:
        a, b = labels[src], labels[dst]
        last = a['code'][-1]
        pred = last['pred'].lstrip('@')
        target = re.search(r'`\((.*?)\)', last['text'])
        reason = 'nvdisasm 控制流'
        if last['op'].startswith('BRA'):
            if target and target[1] == dst:
                reason = f'{pred} 成立：跳转' if pred else '无条件跳转'
            elif pred:
                inverse = pred[1:] if pred.startswith('!') else '!' + pred
                reason = f'{inverse} 成立：顺序继续'
        elif last['op'].startswith('BSYNC'): reason = '汇合后继续（nvdisasm 推导）'
        elif last['op'].startswith('CALL'): reason = '调用/续点（nvdisasm）'
        elif last['op'].startswith('RET'): reason = '返回（nvdisasm 推导）'
        elif last['op'] == 'EXIT' and pred: reason = f'{pred} 不成立：继续；成立则线程退出'
        elif b['start'] == a['end'] + 16: reason = '顺序继续'
        edge = dict(src=a['id'], dst=b['id'], reason=reason, port=port, destination_port=dst_port, attributes=attrs)
        a['successors'].append(edge)
        b['predecessors'].append(edge)
    assert blocks and blocks[0]['start'] == 0
    checked = 0
    for b in blocks:
        for i in b['code']:
            m = re.search(r'`\((.*?)\)', i['text'])
            if i['op'].startswith('BRA') and m:
                assert any(e['dst'] == labels[m[1]]['id'] for e in b['successors']), (b['id'], i)
                checked += 1
    omitted = [instructions[x] for x in sorted(instructions.keys() - used)]
    stats = dict(blocks=len(blocks), edges=len(edges), instructions=len(instructions),
                 cfg_instructions=len(used), omitted_instructions=len(omitted), explicit_branches_checked=checked,
                 wgmma_blocks=[b['id'] for b in blocks if 'WGMMA' in b['tags']],
                 exit_blocks=[b['id'] for b in blocks if '线程退出' in b['tags']])
    return blocks, omitted, stats


PAGE = Path(__file__).with_name('sass_navigator.html').read_text()
SCRIPT = Path(__file__).with_name('sass_navigator.js').read_text()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cubin', type=Path)
    p.add_argument('--function-index', type=int, required=True, help='ELF symbol index for nvdisasm -fun')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--title', required=True)
    p.add_argument('--description', default='')
    p.add_argument('--notes', type=Path)
    p.add_argument('--source-map', type=Path, help='JSON manifest of explicit source snapshots')
    p.add_argument('--ptx', type=Path, help='Same-build PTX from cuobjdump, checked against embedded PTX')
    p.add_argument('--runtime-base', type=lambda x: int(x, 0),
                   help='Optional NCU kernel base address for this exact binary and capture')
    p.add_argument('--nvdisasm', default='/usr/local/cuda/bin/nvdisasm')
    a = p.parse_args()
    out, cubin = a.output.resolve(), a.cubin.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'navigation.json').exists(): raise SystemExit('Use a new output directory; existing navigation is preserved')
    commands = []
    for flags, name in [(['-c', '-g'], 'kernel.sass'), (['-bbcfg', '-poff'], 'blocks.dot'),
                        (['-c', '-gi'], 'inline.sass'), (['-c', '-gp'], 'ptx-lines.sass')]:
        argv = [a.nvdisasm, *flags, '-fun', str(a.function_index), str(cubin)]
        r = subprocess.run(argv, capture_output=True, text=True, check=True, timeout=60)
        (out / name).write_text(r.stdout)
        commands.append(dict(argv=argv, stderr=r.stderr))
    blocks, omitted, stats = extract((out / 'kernel.sass').read_text(), (out / 'blocks.dot').read_text())
    correlation = correlate(cubin, blocks, (out / 'inline.sass').read_text(),
                            (out / 'ptx-lines.sass').read_text(), a.source_map, a.ptx)
    if correlation['ptx']['available']:
        (out / 'embedded.ptx').write_text(correlation['ptx'].pop('text'))
    stats.update(correlation['stats'])
    notes = json.loads(a.notes.read_text()) if a.notes else {}
    data = dict(title=a.title, description=a.description, cubin=str(cubin),
                sha256=hashlib.sha256(cubin.read_bytes()).hexdigest(), function_index=a.function_index,
                runtime_base=a.runtime_base, producer=subprocess.check_output([a.nvdisasm, '--version'], text=True).strip(),
                blocks=blocks, omitted=omitted, validation=stats, notes=notes, commands=commands,
                correlation=correlation)
    lines = [f'// {a.title}', f'// {a.description}', '// CFG: nvdisasm -bbcfg -poff. Offsets are relative to this kernel.',
             '// BSSY target is a reconvergence point, not an immediate branch.', '']
    for b in blocks:
        lines.extend([f"// ===== {b['id']} | 0x{b['start']:x}..0x{b['end']:x} | {', '.join(b['tags'])} =====",
                      '// From: ' + ', '.join(e['src'] for e in b['predecessors']),
                      '// To: ' + '; '.join(e['reason'] + ' -> ' + e['dst'] for e in b['successors'])])
        if text := notes.get('blocks', {}).get(hex(b['start'])): lines.append('// ' + text)
        lines.extend(f"/*{i['pc']:05x}*/ {i['text']};" for i in b['code'])
        lines.append('')
    (out / 'annotated.sass').write_text('\n'.join(lines))
    (out / 'navigation.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    (out / 'validation.json').write_text(json.dumps(stats, indent=2) + '\n')
    payload = json.dumps(data, ensure_ascii=False).replace('<', '\\u003c')
    (out / 'index.html').write_text(PAGE.replace('__TITLE__', html.escape(a.title)).replace('__SCRIPT__', SCRIPT).replace('__DATA__', payload))
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == '__main__':
    main()
