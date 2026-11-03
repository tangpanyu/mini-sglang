"""Read compiler line tables; never infer instruction equivalence from opcodes."""

import hashlib
import json
import re
import struct
from pathlib import Path


def line_records(text):
    """Keep the start of each nvdisasm line range, including unmapped ranges.

    A comment applies until the next comment. An instruction inside that range
    need not originate from the annotated PTX operation (e.g. scheduled QGMMA).
    Do not present inherited range context as a separate per-instruction record.
    """
    result, current, pending, anchor = {}, [], [], None
    for line in text.splitlines():
        if re.match(r'\s*\.section\s+\.text', line):
            current, pending, anchor = [], [], None
        if '//## File ' in line:
            pending.extend([path, int(number)] for path, number in
                           re.findall(r'"([^"]+)", line (\d+)', line))
        match = re.match(r'\s*/\*([0-9a-f]+)\*/', line)
        if match:
            pc = int(match[1], 16)
            if pending:
                current = list(dict.fromkeys((p, n) for p, n in pending if n > 0))
                pending = []
                anchor = pc
            result[pc] = dict(locations=[list(x) for x in current], anchor_pc=anchor,
                              kind=('line' if pc == anchor else 'range') if current else 'none')
    return result


def line_annotations(text):
    return {pc: record['locations'] for pc, record in line_records(text).items()}


def ptx_source_locations(lines, files):
    """Track .loc leaves AND their explicit inlined_at ancestry.

    ptxas input may repeat only a leaf .loc; its previously declared parents
    still apply. A new callsite updates the parent chain at that location.
    """
    parents, current = {}, None
    for line in lines:
        match = re.match(r'\s*\.loc\s+(\d+)\s+(\d+)(?:\s+(\d+))?', line)
        if match:
            current = tuple(int(n or 0) for n in match.groups())
            parent = re.search(r'\binlined_at\s+(\d+)\s+(\d+)\s+(\d+)', line)
            parents[current] = tuple(map(int, parent.groups())) if parent else None
        refs, seen, location = [], set(), current
        while location is not None and location not in seen:
            seen.add(location)
            file_id, number, _ = location
            if file_id in files and number > 0:
                ref = [files[file_id], number]
                if ref not in refs:
                    refs.append(ref)
            location = parents.get(location)
        yield refs


def elf_section(cubin, wanted):
    """Read an uncompressed section of a little-endian ELF64 CUDA binary."""
    blob = Path(cubin).read_bytes()
    if blob[:6] != b'\x7fELF\x02\x01':
        raise ValueError('Expected a little-endian ELF64 cubin')
    table = struct.unpack_from('<Q', blob, 40)[0]
    stride, count, strings = struct.unpack_from('<HHH', blob, 58)
    if stride < 64 or count == 0 or strings >= count:
        raise ValueError('Unsupported ELF section table')
    sections = [struct.unpack_from('<IIQQQQIIQQ', blob, table + i * stride)
                for i in range(count)]
    names_header = sections[strings]
    names = blob[names_header[4]:names_header[4] + names_header[5]]
    for header in sections:
        name = names[header[0]:].split(b'\0', 1)[0].decode()
        if name == wanted:
            if header[2] & 0x800:
                raise ValueError('Compressed ELF sections are not supported')
            start, length = header[4:6]
            if start + length > len(blob):
                raise ValueError('Section extends beyond cubin')
            return blob[start:start + length]
    return None


def ptx_entry_range(lines, function):
    """Find one PTX entry body; register tuple braces are balanced on each line."""
    start, depth, opened = None, 0, False
    for number, line in enumerate(lines, 1):
        if start is None:
            if not re.search(r'\.entry\s+' + re.escape(function) + r'\s*\(', line):
                continue
            start = number
        code = line.split('//', 1)[0]
        depth += code.count('{') - code.count('}')
        opened |= '{' in code
        if opened and depth == 0:
            return start, number
    raise ValueError('Selected kernel entry not found in embedded PTX')


def read_ptx(cubin, function, annotations, ptx_path=None):
    raw = elf_section(cubin, '.nv_debug_ptx_txt')
    if raw is None:
        return dict(available=False, reason='cubin 未包含 .nv_debug_ptx_txt', rows=[])
    # NVIDIA stores each original PTX line as a NUL-terminated string.
    text = raw.replace(b'\0', b'\n').decode('utf-8')
    lines = text.splitlines()
    recorded = {refs[0][1] for refs in annotations.values() if refs
                and refs[0][0] == '.nv_debug_ptx_txt'}
    if any(n < 1 or n > len(lines) for n in recorded):
        raise ValueError('PTX line table points outside its embedded text')
    has_source_locations = False
    if ptx_path:
        candidate = Path(ptx_path).read_text().splitlines()
        if len(candidate) != len(lines):
            raise ValueError('PTX input and embedded PTX have different line counts')
        # The embedded copy omits .loc/.file text and preserves its empty lines.
        # Check all nonempty embedded lines, not just a few matching mnemonics.
        normalize = lambda s: re.sub(r'\s+', '', s)
        for number, (embedded, external) in enumerate(zip(lines, candidate), 1):
            if embedded.strip() and normalize(embedded) != normalize(external):
                raise ValueError(f'PTX differs from cubin at line {number}')
        lines = candidate
        has_source_locations = True
    files = {int(n): path for line in lines
             for n, path in re.findall(r'^\s*\.file\s+(\d+)\s+"([^"]+)"', line)}
    start, end = ptx_entry_range(lines, function)
    wanted = set(range(start, end + 1))
    for number in recorded:
        # Preserve source for compiler-outlined helper instructions as well.
        wanted.update(range(max(1, number - 8), min(len(lines), number + 8) + 1))
    rows = []
    for number, (line, locations) in enumerate(zip(lines, ptx_source_locations(lines, files)), 1):
        if number in wanted:
            instruction = bool(re.match(r'\s*(?:@!?[\w%.$]+\s+)?[a-zA-Z][\w.]*[\s;]', line))
            rows.append(dict(number=number, text=line, source=locations[0] if locations else None,
                             locations=locations, instruction=instruction))
    return dict(available=True, rows=rows, entry_start=start, entry_end=end,
                source_locations=has_source_locations,
                sha256=hashlib.sha256(raw).hexdigest(), total_lines=len(lines),
                external_ptx=str(Path(ptx_path).resolve()) if ptx_path else None,
                text=text, verified_recorded_lines=len(recorded))


def wgmma_candidates(block, rows):
    """List same-shape PTX within this SASS block's line extent, never pair them.

    Multiple MMAs often share one source line. Neither nearest distance nor
    instruction order is proof of a one-to-one compiler mapping.
    """
    lines = [i['ptx_line'] for i in block['code'] if i['ptx_line']]
    if not lines:
        return
    lo, hi = min(lines), max(lines)
    candidates = []
    for row in rows:
        shape = re.match(r'\s*wgmma\.mma_async\.[\w.]*?\.m(\d+)n(\d+)k(\d+)\.', row['text'])
        if shape and lo <= row['number'] <= hi:
            candidates.append((shape.groups(), row['number']))
    for i in block['code']:
        shape = re.match(r'[QH]GMMA\.(\d+)x(\d+)x(\d+)\.', i['op'])
        if shape:
            i['ptx_candidates'] = [n for dims, n in candidates if dims == shape.groups()]


def correlate(cubin, blocks, inline_sass, ptx_sass, manifest_path=None, ptx_path=None):
    inline = line_records(inline_sass)
    ptx_records = line_records(ptx_sass)
    ptx_refs = {pc: record['locations'] for pc, record in ptx_records.items()}
    ptx = read_ptx(cubin, blocks[0]['label'], ptx_refs, ptx_path)
    manifest = json.loads(Path(manifest_path).read_text()) if manifest_path else {}
    referenced = set()
    for block in blocks:
        for instruction in block['code']:
            pc = instruction['pc']
            record = inline.get(pc, dict(locations=[], kind='none', anchor_pc=None))
            locations = list(record['locations'])
            instruction['locations'] = locations
            instruction['source_mapping'] = dict(kind=record['kind'], anchor_pc=record['anchor_pc'])
            refs = ptx_refs.get(pc, [])
            instruction['ptx_line'] = (refs[0][1] if ptx['available'] and refs
                                       and refs[0][0] == '.nv_debug_ptx_txt' else None)
            record = ptx_records.get(pc, dict(kind='none', anchor_pc=None))
            instruction['ptx_mapping'] = dict(kind=record['kind'] if instruction['ptx_line'] else 'none',
                                               anchor_pc=record['anchor_pc'])
            referenced.update(p for p, n in locations)
        wgmma_candidates(block, ptx['rows'])
    referenced.update(path for row in ptx['rows'] for path, _ in row['locations'])
    sources = []
    for name in sorted(referenced):
        info = manifest.get('files', {}).get(name, {})
        record = dict(id=f's{len(sources)}', debug_path=name, lines=[],
                      status='未提供源码快照', verified=False)
        # Embed only explicitly provided paths, never arbitrary debug paths.
        if info:
            path = Path(info['path'])
            blob = path.read_bytes()
            digest = hashlib.sha256(blob).hexdigest()
            if info.get('sha256') and digest != info['sha256']:
                raise ValueError(f'Source snapshot hash mismatch: {path}')
            record.update(lines=blob.decode('utf-8').splitlines(), local_path=str(path.resolve()),
                          sha256=digest, status=info.get('status', '用户指定源码'),
                          verified=bool(info.get('verified', False)))
        sources.append(record)
    primary = manifest.get('primary_source')
    if primary is None:
        primary = next((s['debug_path'] for s in sources if s['debug_path'].endswith('.cu')), None)
    instructions = [i for b in blocks for i in b['code']]
    return dict(sources=sources, primary_source=primary, ptx=ptx,
                stats=dict(source_files=len(sources), embedded_sources=sum(bool(s['lines']) for s in sources),
                           source_mapped_instructions=sum(bool(i['locations']) for i in instructions),
                           ptx_mapped_instructions=sum(i['ptx_line'] is not None for i in instructions),
                           ptx_line_starts=sum(i['ptx_mapping']['kind'] == 'line' for i in instructions),
                           ptx_range_context=sum(i['ptx_mapping']['kind'] == 'range' for i in instructions)))
