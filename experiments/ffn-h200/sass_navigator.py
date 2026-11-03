#!/usr/bin/env python3
"""Offline SM90 SASS navigator using nvdisasm's basic-block CFG; no GPU work.

Example (the function index is the ELF symbol index from readelf -Ws):
    python sass_navigator.py kernel.cubin --function-index 47 \
        --output /tmp/ffn-sass --title 'FFN v3'

Open OUTPUT/index.html in a browser. The output also preserves the original
SASS, NVIDIA's DOT graph, a JSON index, and a block-annotated text listing.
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


PAGE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__ · SASS 导航</title>
<style>
:root{color-scheme:dark;--bg:#10151c;--panel:#18212c;--line:#344356;--text:#e2eaf3;--dim:#a1b1c4;--link:#83c5ff}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.6 system-ui,sans-serif}a{color:var(--link);text-decoration:none}a:hover{text-decoration:underline}button,input,select{font:inherit;color:inherit;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:7px 10px}button,a{cursor:pointer}header{padding:16px 24px;border-bottom:1px solid var(--line)}h1{font-size:22px;margin:0 0 4px}h2{font-size:20px;margin:0 0 12px}p{margin:8px 0}.dim{color:var(--dim)}.layout{display:grid;grid-template-columns:310px minmax(0,1fr);height:calc(100vh - 112px)}aside{padding:16px;overflow:auto;border-right:1px solid var(--line)}main{padding:22px 28px;overflow:auto}.tools{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}input{width:100%}aside a.item{display:block;padding:10px 8px;border-bottom:1px solid #263344}aside a.selected{background:#263b50;border-radius:6px}.small{font-size:12px}.tag{display:inline-block;border:1px solid #49637f;border-radius:4px;font-size:12px;padding:1px 5px;margin:2px 4px 2px 0;color:#aad5ff}.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 18px;margin:12px 0}.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}.edge{display:block;margin:6px 0}details{margin:10px 0}summary{cursor:pointer;color:var(--link)}code,pre{font-family:ui-monospace,SFMono-Regular,Consolas,monospace}table{width:100%;border-collapse:collapse}td{padding:4px 10px;border-bottom:1px solid #233141;vertical-align:top}td.pc{white-space:nowrap;color:var(--dim);width:80px}.inst{white-space:pre}.source{font-size:12px;min-width:150px;color:var(--dim)}.code-scroll{overflow:auto;border:1px solid var(--line);border-radius:7px}tr.hit{background:#3f4021}tr.math{background:#15322e}tr.ctrl{background:#272741}pre{white-space:pre-wrap;margin:8px 0;line-height:1.7}#message{color:#ffd28a}.tour{display:flex;flex-wrap:wrap;gap:8px}.tour a{border:1px solid #49637f;padding:5px 9px;border-radius:5px}@media(max-width:850px){.layout{grid-template-columns:230px minmax(0,1fr)}main{padding:16px}.cols{grid-template-columns:1fr}}
</style>
<header><h1>__TITLE__ · SASS 基本块导航</h1><div id="subtitle" class="dim"></div></header>
<div class="layout"><aside><a href="#overview">← 阅读入口 / 版本说明</a><div class="tools"><button id="back">返回上一处</button><button id="entry">kernel 入口</button></div><input id="search" aria-label="搜索地址、块名、指令" placeholder="地址 / .L_x 标签 / QGMMA / 源码行"><div class="tools"><select id="filter" aria-label="筛选基本块"><option value="">全部基本块</option><option>WGMMA</option><option>等待检查</option><option>TMA 加载</option><option>线程退出</option><option>控制流汇合</option></select><button id="go">定位地址</button></div><div id="message"></div><div id="count" class="dim small"></div><nav id="list"></nav></aside><main id="main"></main></div>
<script type="application/json" id="data">__DATA__</script>
<script>
const D=JSON.parse(document.querySelector('#data').textContent), B=D.blocks, byId=Object.fromEntries(B.map(b=>[b.id,b])), byLabel=Object.fromEntries(B.map(b=>[b.label,b]));
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const hex=p=>'0x'+p.toString(16), name=b=>'B'+b.start.toString(16).padStart(5,'0'), link=(b,label)=>`<a href="#${b.id}">${esc(label||name(b))}</a>`;
const tags=b=>b.tags.map(t=>`<span class="tag">${esc(t)}</span>`).join(''), desc=b=>D.notes.blocks?.[hex(b.start)]||'';
const ops=b=>Object.entries(b.ops).filter(([k])=>/GMMA|FFMA|FMUL|LDS|STG|STS|UTMA|BRA|BSYNC|EXIT/.test(k)).map(([k,v])=>`${k} × ${v}`).join(' · ');
const S=D.validation;document.querySelector('#subtitle').textContent=`${S.blocks} 个基本块 · ${S.edges} 条 CFG 边 · ${S.instructions} 条指令（含 CFG 未列部分） · ${D.description}`;
function address(q){if(!/^(0x)?[0-9a-f]+$/i.test(q))return null;let n=parseInt(q,16);if(D.runtime_base&&n>=D.runtime_base)n-=D.runtime_base;return Number.isSafeInteger(n)?n:null}
function at(q){const p=address(q);return p===null?null:B.find(b=>b.code.some(i=>i.pc===p))}
function listing(){const q=document.querySelector('#search').value.trim(),f=document.querySelector('#filter').value,exact=at(q);const rows=B.filter(b=>(!f||b.tags.includes(f))&&(!q||(exact?exact.id===b.id:[name(b),b.label,hex(b.start),desc(b),...b.code.map(i=>i.text+' '+(i.source||[]).join(':'))].join(' ').toLowerCase().includes(q.toLowerCase()))));document.querySelector('#count').textContent=`显示 ${rows.length} / ${B.length} 块`;document.querySelector('#list').innerHTML=rows.map(b=>`<a class="item ${location.hash.split('/')[0]==='#'+b.id?'selected':''}" href="#${b.id}"><b>${name(b)}</b> <span class="small dim">${hex(b.start)}—${hex(b.end)}</span><div>${tags(b)}</div><div class="small dim">${b.code.length} 条 · ${esc(desc(b)||ops(b))}</div></a>`).join('')}
function overview(){document.querySelector('#main').innerHTML=`<h2>先找路径，再看块内指令</h2><p>${esc(D.notes.intro||'点击左侧基本块，右侧只显示这一块。通过前驱和后继走控制流，不按文件距离猜执行顺序。')}</p><div class="card"><b>从这里开始</b><div class="tour">${link(B[0],'kernel 入口')}${(D.notes.bookmarks||[]).map(m=>{const b=at(m.address);return b?link(b,m.title):''}).join('')}</div></div><div class="card"><b>跳转怎么读</b><pre>@P0 BRA target  ：P0 成立走 target；否则继续下一块
@!P0 BRA target ：P0 不成立走 target；否则继续下一块
BRA target      ：无条件跳转
EXIT            ：当前线程退出 kernel；带谓词时有条件
BSSY / BSYNC    ：记录/处理分支汇合；BSSY 的目标不是立即跳过去</pre><p>一个基本块从入口连续走到末尾，末尾可能有多个后继。带谓词的普通计算不一定产生新的控制流边。整个 kernel 也可能有多个 EXIT。</p></div><div class="card"><b>为什么地址跳很远</b><p>${esc(D.notes.far_jump||'地址是指令在二进制中的存放位置。执行顺序由跳转决定；等待循环或辅助函数可能放在远处。')}</p></div><details><summary>版本与原始证据</summary><p>${esc(D.description)}</p><p>cubin：${esc(D.cubin)}<br>SHA256：<code>${D.sha256}</code><br>ELF symbol index：${D.function_index}<br>${esc(D.producer)}</p><p>源码行由编译器提供，用于定位；优化后可能与源码顺序交错。这里没有采集耗时，也不推断各边实际执行概率。</p><p><a href="kernel.sass">原始 SASS</a> · <a href="blocks.dot">官方 CFG</a> · <a href="annotated.sass">按块加注释的纯文本</a> · <a href="navigation.json">完整索引</a></p><p>CFG 未列出 ${D.omitted.length} 条指令，保存在索引 omitted 字段；是否为对齐填充需对照原始汇编。</p>${D.runtime_base?`<p>支持指定 NCU 报告绝对 PC；kernel 基址 ${hex(D.runtime_base)}，其他运行基址可能不同。</p>`:''}</details>`}
function inst(i){return esc(i.text).replace(/`\((.*?)\)/g,(whole,label)=>byLabel[label]?`<a href="#${byLabel[label].id}">${esc(label)} (${hex(byLabel[label].start)})</a>`:whole)}
function render(){const [id,pc]=location.hash.slice(1).split('/'),b=byId[id];listing();if(!b){overview();return}const selected=pc?parseInt(pc,16):null;
const prev=b.predecessors.map(e=>`<div class="edge">${link(byId[e.src])} → ${esc(e.reason)}</div>`).join('')||'<span class="dim">无前驱（入口或 CFG 孤立块）</span>';
const next=b.successors.map(e=>`<div class="edge">${esc(e.reason)} → ${link(byId[e.dst])}</div>`).join('')||'<span class="dim">无后继；检查末尾 EXIT / RET</span>';
document.querySelector('#main').innerHTML=`<h2>${name(b)} · ${hex(b.start)}—${hex(b.end)}</h2><div>${tags(b)}</div><p class="dim">${esc(b.label.length>90?'kernel / function entry':b.label)} · ${b.code.length} 条指令 · ${esc(ops(b))}</p>${desc(b)?`<div class="card">${esc(desc(b))}</div>`:''}<div class="cols"><div class="card"><b>从哪里进入</b>${prev}</div><div class="card"><b>从哪里出去</b>${next}</div></div><div class="code-scroll"><table><thead><tr><td>偏移</td><td>实际 SASS</td><td>编译器源码映射</td></tr></thead><tbody>${b.code.map(i=>{const c=i.pc===selected?'hit':i.op.includes('GMMA')?'math':/^(BRA|BSSY|BSYNC|EXIT|RET|CALL)/.test(i.op)?'ctrl':'';return `<tr id="pc_${i.pc.toString(16)}" class="${c}"><td class="pc"><a href="#${b.id}/${i.pc.toString(16)}">${hex(i.pc)}</a></td><td class="inst"><code>${inst(i)}</code></td><td class="source" title="${esc(i.source?.[0]||'')}">${i.source?esc(i.source[0].split('/').pop()+':'+i.source[1]):'无行号'}</td></tr>`}).join('')}</tbody></table></div><p class="dim small">跨块请使用上方后继链接；BSSY 目标链接仅用于查看汇合点。</p>`;document.querySelector('#main').scrollTop=0;if(selected!==null)document.querySelector('#pc_'+selected.toString(16))?.scrollIntoView({block:'center'})}
function go(){const q=document.querySelector('#search').value.trim(),b=at(q)||byLabel[q]||B.find(b=>name(b).toLowerCase()===q.toLowerCase());document.querySelector('#message').textContent=b?'':'没有找到该地址或块名';if(b){const p=address(q);location.hash=b.id+(p!==null&&b.code.some(i=>i.pc===p)?'/'+p.toString(16):'')}}
document.querySelector('#search').addEventListener('input',listing);document.querySelector('#filter').addEventListener('change',listing);document.querySelector('#go').onclick=go;document.querySelector('#search').addEventListener('keydown',e=>{if(e.key==='Enter')go()});document.querySelector('#back').onclick=()=>history.back();document.querySelector('#entry').onclick=()=>location.hash=B[0].id;window.addEventListener('hashchange',render);render();
</script></html>'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cubin', type=Path)
    p.add_argument('--function-index', type=int, required=True, help='ELF symbol index for nvdisasm -fun')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--title', required=True)
    p.add_argument('--description', default='')
    p.add_argument('--notes', type=Path)
    p.add_argument('--runtime-base', type=lambda x: int(x, 0),
                   help='Optional NCU kernel base address for this exact binary and capture')
    p.add_argument('--nvdisasm', default='/usr/local/cuda/bin/nvdisasm')
    a = p.parse_args()
    out, cubin = a.output.resolve(), a.cubin.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'navigation.json').exists(): raise SystemExit('Use a new output directory; existing navigation is preserved')
    commands = []
    for flags, name in [(['-c', '-g'], 'kernel.sass'), (['-bbcfg', '-poff'], 'blocks.dot')]:
        argv = [a.nvdisasm, *flags, '-fun', str(a.function_index), str(cubin)]
        r = subprocess.run(argv, capture_output=True, text=True, check=True, timeout=60)
        (out / name).write_text(r.stdout)
        commands.append(dict(argv=argv, stderr=r.stderr))
    blocks, omitted, stats = extract((out / 'kernel.sass').read_text(), (out / 'blocks.dot').read_text())
    notes = json.loads(a.notes.read_text()) if a.notes else {}
    data = dict(title=a.title, description=a.description, cubin=str(cubin),
                sha256=hashlib.sha256(cubin.read_bytes()).hexdigest(), function_index=a.function_index,
                runtime_base=a.runtime_base, producer=subprocess.check_output([a.nvdisasm, '--version'], text=True).strip(),
                blocks=blocks, omitted=omitted, validation=stats, notes=notes, commands=commands)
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
    (out / 'index.html').write_text(PAGE.replace('__TITLE__', html.escape(a.title)).replace('__DATA__', payload))
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == '__main__':
    main()
