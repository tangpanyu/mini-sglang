/* Offline view. All source and line-table data is embedded by the generator. */
'use strict';
const D = JSON.parse(document.querySelector('#data').textContent);
const B = D.blocks, C = D.correlation || {sources: [], ptx: {available: false, rows: []}};
const byId = new Map(B.map(b => [b.id, b]));
const byLabel = new Map(B.map(b => [b.label, b]));
const sources = new Map(C.sources.map(s => [s.debug_path, s]));
const sourceIds = new Map(C.sources.map(s => [s.id, s]));
const instructions = B.flatMap(b => b.code.map(i => ({...i, block: b.id})));
const byPC = new Map(instructions.map(i => [i.pc, i]));
const ptxRows = new Map(C.ptx.rows.map(row => [row.number, row]));
const sourceToSass = new Map(), sourceToPtx = new Map(), ptxToSass = new Map();
const key = (path, line) => JSON.stringify([path, line]);
function append(map, k, value) { if (!map.has(k)) map.set(k, []); map.get(k).push(value); }
for (const i of instructions) {
    for (const [path, line] of i.locations || (i.source ? [i.source] : [])) append(sourceToSass, key(path, line), i);
    if (i.ptx_line) append(ptxToSass, i.ptx_line, i);
}
for (const row of C.ptx.rows) if (row.source) append(sourceToPtx, key(...row.source), row);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const hex = n => '0x' + n.toString(16), name = b => 'B' + b.start.toString(16).padStart(5, '0');
const fileName = path => path.split('/').pop();
const link = (b, text) => `<a href="#${b.id}">${esc(text || name(b))}</a>`;
const tags = b => b.tags.map(t => `<span class="tag">${esc(t)}</span>`).join('');
const desc = b => D.notes.blocks?.[hex(b.start)] || '';
let showPtx = false, activeBlock = B[0], activeSource = null, activeLine = null;
let visiblePtxCenter = null, ptxMatches = [], sourceRelated = [], selectedPC = null;
document.querySelector('#subtitle').textContent = `${D.validation.blocks} 个基本块 · 点击源码、PTX 或 SASS 联动定位 · 离线阅读`;
document.querySelector('#toggle-ptx').disabled = !C.ptx.available;
function address(q) {
    if (!/^(0x)?[0-9a-f]+$/i.test(q)) return null;
    let n = parseInt(q, 16); if (D.runtime_base && n >= D.runtime_base) n -= D.runtime_base;
    return Number.isSafeInteger(n) ? n : null;
}
function listing() {
    const q = document.querySelector('#search').value.trim(), filter = document.querySelector('#filter').value;
    const exact = byPC.get(address(q));
    const rows = B.filter(b => (!filter || b.tags.includes(filter)) && (!q || (exact ? exact.block === b.id :
        [name(b), b.label, hex(b.start), desc(b), ...b.code.map(i => i.text + ' ' + (i.locations || [i.source]).filter(Boolean).map(x => x.join(':')).join(' '))].join(' ').toLowerCase().includes(q.toLowerCase()))));
    document.querySelector('#count').textContent = `${rows.length} / ${B.length} 个基本块`;
    document.querySelector('#list').innerHTML = rows.map(b => `<a class="item ${b.id === activeBlock?.id ? 'selected' : ''}" href="#${b.id}"><b>${name(b)}</b><div class="small dim">${hex(b.start)}—${hex(b.end)} · ${b.code.length} 条</div>${tags(b)}</a>`).join('');
}
function overview() {
    document.querySelector('#main').innerHTML = `<div class="overview"><h2>源码 → PTX → SASS，接着沿基本块走</h2><p>${esc(D.notes.intro || '选择一个基本块，再点其中一条指令。')}</p>
    <div class="card"><b>从这里开始</b><div class="tour">${link(B[0], 'kernel 入口')}${(D.notes.bookmarks || []).map(m => {const i = byPC.get(address(m.address)); return i ? link(byId.get(i.block), m.title) : '';}).join('')}</div></div>
    <div class="card"><p>① 点 SASS：定位编译器记录的源码行和 PTX 行；可切换内联调用位置。</p><p>② 点源码：列出这一行关联的 SASS，包含其他基本块中的位置。</p><p>③ 点 PTX：列出记录到这一行的 SASS。没有记录时明确显示“无映射”。</p><p>④ 点前驱、后继或 BRA 目标：沿控制流继续。上方可隐藏 PTX，扩大源码和 SASS。</p></div>
    <div class="card"><b>行号能说明什么</b><p>对应来自编译器调试行号，可能一对多、重排或缺失。尤其内联汇编，QGMMA 的标注可能落在相邻的描述符计算或 scale 语句；界面不会把它改成猜测的“正确来源”。这不是寄存器依赖图。</p><p class="dim">${esc(D.notes.far_jump || '')}</p></div>
    <details><summary>版本、源码快照与原始证据</summary><p>${esc(D.description)}</p><p>cubin SHA256：<code>${D.sha256}</code><br>ELF symbol index：${D.function_index}</p><p>已嵌入 ${C.stats?.embedded_sources || 0}/${C.sources.length} 份源码。每份源码单独显示来源；没有快照的文件不会用同名文件猜配。</p><p><a href="kernel.sass">原始 SASS</a> · <a href="inline.sass">内联调用行号</a> · <a href="ptx-lines.sass">SASS→PTX 行号</a> · <a href="embedded.ptx">原始嵌入 PTX</a> · <a href="blocks.dot">官方 CFG</a> · <a href="annotated.sass">分块文本</a> · <a href="navigation.json">完整索引</a></p><p>未进行 GPU 计时；此处没有分支频率或实际等待时长。</p></details></div>`;
}
function sourceRoute(source, line, block = activeBlock.id) {
    const hits = sourceToSass.get(key(source.debug_path, line)) || [];
    const target = hits.find(i => i.block === block) || hits[0];
    return `#${target?.block || block}?src=${source.id}&line=${line}`;
}
function ptxRoute(line, block = activeBlock.id) { return `#${block}?ptx=${line}`; }
function sassRoute(i) { return `#${i.block}/${i.pc.toString(16)}`; }
function preferredSource(i) {
    const refs = i?.locations || (i?.source ? [i.source] : []);
    return refs.find(x => x[0] === C.primary_source) || refs[0] || null;
}
function edgeMarkup(block, previous) {
    const edges = previous ? block.predecessors : block.successors;
    return edges.map(e => `<span>${link(byId.get(previous ? e.src : e.dst))} · ${esc(e.reason)}</span>`).join('') ||
        `<span class="dim">${previous ? '入口 / 无前驱' : '无后继，查看 EXIT / RET'}</span>`;
}
function instructionMarkup(i) {
    return esc(i.text).replace(/`\((.*?)\)/g, (whole, label) => byLabel.has(label) ?
        `<a href="#${byLabel.get(label).id}">${esc(label)} (${hex(byLabel.get(label).start)})</a>` : whole);
}
function render() {
    const [path, query = ''] = location.hash.slice(1).split('?'), [id, pcText] = path.split('/');
    const block = byId.get(id); activeBlock = block || B[0]; listing();
    document.querySelector('#toggle-ptx').textContent = showPtx ? '隐藏 PTX' : '显示 PTX';
    if (!block) { overview(); return; }
    const params = new URLSearchParams(query), source = sourceIds.get(params.get('src'));
    const ptxLine = Number(params.get('ptx')) || null;
    const first = block.code.find(i => i.op.includes('GMMA')) || block.code[0];
    const selected = pcText ? byPC.get(parseInt(pcText, 16)) : byPC.get(first.pc);
    selectedPC = source || ptxLine ? null : selected?.pc;
    const sourceRef = source ? [source.debug_path, Number(params.get('line'))] :
        ptxLine ? ptxRows.get(ptxLine)?.source : preferredSource(selected);
    activeSource = sources.get(sourceRef?.[0]) || sources.get(C.primary_source) || C.sources[0] || null;
    activeLine = sourceRef?.[1] || null;
    const sourceHits = sourceRef ? sourceToSass.get(key(...sourceRef)) || [] : [];
    sourceRelated = source ? sourceHits : ptxLine ? ptxToSass.get(ptxLine) || [] : sourceHits;
    ptxMatches = source ? (sourceToPtx.get(key(...sourceRef)) || []).map(row => row.number) :
        ptxLine ? [ptxLine] : selected?.ptx_line ? [selected.ptx_line] : [];
    visiblePtxCenter = ptxLine || ptxMatches[0] || C.ptx.entry_start || null;
    const relatedPCs = new Set(sourceRelated.map(i => i.pc));
    const selectedInstructions = selectedPC !== null ? [byPC.get(selectedPC)] : sourceRelated;
    document.querySelector('#main').innerHTML = `<div class="block-head"><h2>${name(block)} · ${hex(block.start)}—${hex(block.end)}</h2>${tags(block)}
        <div class="edges"><div>进入：${edgeMarkup(block, true)}</div><div>出去：${edgeMarkup(block, false)}</div></div>
        <p class="block-note">${esc(desc(block))}</p><p class="mapping-note">编译器行号用于定位；优化 / 内联汇编可能标到相邻语句，不代表指令严格一一对应。</p></div>
        <div class="panes ${showPtx ? 'three' : ''}">
        <section class="pane"><div class="pane-head"><h3>源码 <span class="dim small">点击行号 → SASS</span></h3><select id="source-file" aria-label="源码文件">${C.sources.map(s => `<option value="${s.id}" ${s === activeSource ? 'selected' : ''}>${esc(fileName(s.debug_path))}${s.lines.length ? '' : '（缺快照）'}</option>`).join('')}</select><div id="source-path" class="path"></div><div class="tools small">行 <input id="source-line" type="number" min="1" value="${activeLine || ''}"><button id="source-go">定位</button></div></div><div class="scroll" id="source-code"></div><div class="status" id="source-status"></div></section>
        <section class="pane ${showPtx ? '' : 'hidden'}" id="ptx-pane"><div class="pane-head"><h3>PTX <span class="dim small">编译器行号</span></h3><div class="tools"><input id="ptx-search" placeholder="wgmma / 行号" aria-label="搜索 PTX"><button id="ptx-find">查找</button><button id="ptx-prev">上一段</button><button id="ptx-next">下一段</button></div><div class="small dim" id="ptx-caption"></div></div><div class="hits" id="ptx-hits"></div><div class="scroll" id="ptx-code"></div><div class="status">PTX 来自同一 cubin；点一行可查 SASS 标注。</div></section>
        <section class="pane"><div class="pane-head"><h3>SASS <span class="dim small">${block.code.length} 条 · 点击指令联动</span></h3><div class="small" id="selection-summary"></div><div class="stack" id="inline-stack"></div></div><div class="hits" id="sass-hits"></div><div class="scroll" id="sass-code"><table><tbody>${block.code.map(i => `<tr id="pc_${i.pc.toString(16)}" data-pc="${i.pc}" class="selectable ${i.pc === selectedPC ? 'selected-line' : relatedPCs.has(i.pc) ? 'related-line' : ''} ${i.op.includes('GMMA') ? 'math' : /^(BRA|BSSY|BSYNC|EXIT|RET|CALL)/.test(i.op) ? 'branch' : ''}"><td class="number"><a href="#${block.id}/${i.pc.toString(16)}">${hex(i.pc)}</a></td><td class="code">${instructionMarkup(i)}</td></tr>`).join('')}</tbody></table></div><div class="status">前驱 / 后继来自 nvdisasm；BSSY 目标是汇合点。</div></section></div>`;
    const text = source ? `${fileName(source.debug_path)}:${activeLine} → ${sourceRelated.length} 条 SASS` :
        ptxLine ? `PTX:${ptxLine} → ${sourceRelated.length} 条 SASS${sourceRelated.length ? '' : '（无行号映射）'}` :
        `${hex(selected.pc)} · 标注 PTX ${selected.ptx_line || '缺失'}`;
    document.querySelector('#selection-summary').textContent = text;
    const inlineRefs = selectedPC !== null ? selected.locations || [] : [];
    document.querySelector('#inline-stack').innerHTML = inlineRefs.map(([path, line]) => {
        const s = sources.get(path); return s ? `<button data-source-id="${s.id}" data-source-line="${line}" title="${esc(path)}">${esc(fileName(path))}:${line}</button>` : '';
    }).join(' → ');
    document.querySelector('#sass-hits').innerHTML = source || ptxLine ? sourceRelated.map(i => `<a href="${sassRoute(i)}">${name(byId.get(i.block))}/${hex(i.pc)}</a>`).join('') : '';
    const sourceLines = new Set(selectedInstructions.flatMap(i => (i.locations || []).filter(x => x[0] === activeSource?.debug_path).map(x => x[1])));
    renderSource(sourceLines);
    renderPtx();
    bindPanes();
    scrollToRow('sass-code', selectedPC !== null ? 'pc_' + selectedPC.toString(16) : sourceRelated.find(i => i.block === block.id) ? 'pc_' + sourceRelated.find(i => i.block === block.id).pc.toString(16) : null);
}
function scrollToRow(containerId, rowId) {
    const box = document.getElementById(containerId), row = document.getElementById(rowId);
    if (box && row) box.scrollTop += row.getBoundingClientRect().top - box.getBoundingClientRect().top - box.clientHeight / 3;
}
function renderSource(highlight = new Set()) {
    const s = activeSource, box = document.querySelector('#source-code');
    document.querySelector('#source-path').textContent = s?.debug_path || '无源码记录';
    document.querySelector('#source-path').title = s?.debug_path || '';
    document.querySelector('#source-status').textContent = s ? s.status : '未提供源码';
    if (!s?.lines.length) { box.innerHTML = '<p class="context-message">没有提供这份源码快照，仍可查看 SASS 与 PTX。</p>'; return; }
    box.innerHTML = `<table><tbody>${s.lines.map((line, index) => {const n = index + 1, mapped = sourceToSass.has(key(s.debug_path, n)); return `<tr id="source_${n}" data-source-id="${s.id}" data-source-line="${n}" class="selectable ${n === activeLine ? 'selected-line' : highlight.has(n) ? 'related-line' : ''}"><td class="number">${mapped ? '• ' : ''}${n}</td><td class="code">${esc(line)}</td></tr>`;}).join('')}</tbody></table>`;
    scrollToRow('source-code', 'source_' + activeLine);
}
function renderPtx() {
    const box = document.querySelector('#ptx-code'); if (!box) return;
    if (!C.ptx.available) { box.innerHTML = '<p class="context-message">没有嵌入 PTX。</p>'; return; }
    const center = visiblePtxCenter || C.ptx.entry_start;
    const rows = C.ptx.rows.filter(r => r.number >= center - 32 && r.number <= center + 65);
    const highlighted = new Set(ptxMatches);
    document.querySelector('#ptx-caption').textContent = `显示原始行 ${rows[0]?.number || '—'}—${rows.at(-1)?.number || '—'}；保留前后文`;
    document.querySelector('#ptx-hits').innerHTML = ptxMatches.length > 1 ? `关联 PTX 行 ${ptxMatches.length} 处：` + ptxMatches.map(n => `<a href="${ptxRoute(n)}">${n}</a>`).join('') : '';
    box.innerHTML = `<table><tbody>${rows.map(row => `<tr id="ptx_${row.number}" data-ptx-line="${row.number}" class="selectable ${highlighted.has(row.number) ? 'selected-line' : ''}"><td class="number">${row.number}</td><td class="code">${esc(row.text)}</td></tr>`).join('')}</tbody></table>`;
    scrollToRow('ptx-code', 'ptx_' + center);
}
function bindPanes() {
    document.querySelector('#source-file').onchange = event => {const s = sourceIds.get(event.target.value); location.hash = sourceRoute(s, 1);};
    document.querySelector('#source-go').onclick = () => {const n = Number(document.querySelector('#source-line').value); if (activeSource && Number.isInteger(n) && n > 0) location.hash = sourceRoute(activeSource, n);};
    document.querySelector('#source-line').onkeydown = e => {if (e.key === 'Enter') document.querySelector('#source-go').click();};
    document.querySelector('#main').onclick = e => {
        if (e.target.closest('a')) return;
        const source = e.target.closest('[data-source-line]');
        if (source) {location.hash = sourceRoute(sourceIds.get(source.dataset.sourceId), Number(source.dataset.sourceLine)); return;}
        const ptx = e.target.closest('[data-ptx-line]');
        if (ptx) {const n = Number(ptx.dataset.ptxLine), matches = ptxToSass.get(n) || []; const target = matches.find(i => i.block === activeBlock.id) || matches[0]; location.hash = ptxRoute(n, target?.block || activeBlock.id); return;}
        const sass = e.target.closest('[data-pc]'); if (sass) location.hash = sassRoute(byPC.get(Number(sass.dataset.pc)));
    };
    document.querySelector('#ptx-prev').onclick = () => {visiblePtxCenter = Math.max(C.ptx.rows[0].number, visiblePtxCenter - 80); renderPtx();};
    document.querySelector('#ptx-next').onclick = () => {visiblePtxCenter = Math.min(C.ptx.rows.at(-1).number, visiblePtxCenter + 80); renderPtx();};
    document.querySelector('#ptx-find').onclick = () => {
        const q = document.querySelector('#ptx-search').value.trim(); if (!q) return;
        const number = /^\d+$/.test(q) ? Number(q) : null;
        const found = number ? ptxRows.get(number) : C.ptx.rows.find(r => r.number > visiblePtxCenter && r.text.toLowerCase().includes(q.toLowerCase())) || C.ptx.rows.find(r => r.text.toLowerCase().includes(q.toLowerCase()));
        if (found) {visiblePtxCenter = found.number; ptxMatches = [found.number]; renderPtx();} else document.querySelector('#ptx-caption').textContent = '当前 kernel 范围内没有匹配的 PTX';
    };
    document.querySelector('#ptx-search').onkeydown = e => {if (e.key === 'Enter') document.querySelector('#ptx-find').click();};
}
function go() {
    const q = document.querySelector('#search').value.trim(), instruction = byPC.get(address(q));
    const block = byLabel.get(q) || B.find(b => name(b).toLowerCase() === q.toLowerCase());
    if (instruction || block) {document.querySelector('#message').textContent = ''; location.hash = instruction ? sassRoute(instruction) : '#' + block.id;}
    else document.querySelector('#message').textContent = '未找到地址或基本块；文本搜索结果见下方。';
}
document.querySelector('#search').addEventListener('input', listing);
document.querySelector('#filter').addEventListener('change', listing);
document.querySelector('#go').onclick = go;
document.querySelector('#search').onkeydown = e => {if (e.key === 'Enter') go();};
document.querySelector('#back').onclick = () => history.back();
document.querySelector('#entry').onclick = () => {location.hash = '#' + B[0].id;};
document.querySelector('#toggle-ptx').onclick = () => {showPtx = !showPtx; render();};
window.addEventListener('hashchange', render);
render();
