"""Import CUDA binaries and explicit source trees without executing user code."""
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import uuid
from pathlib import Path

from correlation import elf_section, line_records

HERE = Path(__file__).resolve().parent


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def cuda_tool(name):
    found = shutil.which(name)
    if not found:
        home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH') or '/usr/local/cuda'
        candidate = Path(home) / 'bin' / name
        found = str(candidate) if candidate.is_file() else None
    if not found:
        raise ValueError(f'找不到 {name}；请将 CUDA Toolkit 的 bin 目录加入 PATH')
    return found


def run(argv, *, cwd=None, input=None):
    result = subprocess.run(list(map(str, argv)), cwd=cwd, input=input, text=True,
                            capture_output=True, timeout=90)
    if result.returncode:
        raise ValueError(f'{Path(argv[0]).name} 失败：{(result.stderr or result.stdout)[-3000:]}')
    return result.stdout


def cuda_elf(blob):
    return len(blob) >= 64 and blob[:6] == b'\x7fELF\x02\x01' and struct.unpack_from('<H', blob, 18)[0] == 190


def elf_info(blob):
    if not cuda_elf(blob):
        raise ValueError('需要 little-endian ELF64 CUDA cubin')
    table = struct.unpack_from('<Q', blob, 40)[0]
    stride, count, names_index = struct.unpack_from('<HHH', blob, 58)
    if stride < 64 or not count or names_index >= count or table + stride * count > len(blob):
        raise ValueError('无效的 cubin section table')
    sections = [struct.unpack_from('<IIQQQQIIQQ', blob, table + i * stride) for i in range(count)]
    program_table = struct.unpack_from('<Q', blob, 32)[0]
    program_stride, program_count = struct.unpack_from('<HH', blob, 54)
    if program_count and program_stride < 56:
        raise ValueError('无效的 cubin program header table')
    extent = max(table + stride * count, program_table + program_stride * program_count)
    for section in sections:
        if section[1] != 8:  # SHT_NOBITS occupies no file bytes.
            extent = max(extent, section[4] + section[5])
    if extent > len(blob):
        raise ValueError('cubin section 超出文件范围')
    names_section = sections[names_index]
    names = blob[names_section[4]:names_section[4] + names_section[5]]

    def cstring(data, offset):
        if offset >= len(data):
            raise ValueError('无效的 ELF 字符串偏移')
        return data[offset:].split(b'\0', 1)[0].decode('utf-8')

    names = [cstring(names, s[0]) for s in sections]
    kernels = []
    for section in sections:
        if section[1] != 2:
            continue
        if section[9] < 24 or section[6] >= count:
            raise ValueError('无效的 ELF symbol table')
        strings = sections[section[6]]
        strings = blob[strings[4]:strings[4] + strings[5]]
        for index, offset in enumerate(range(section[4], section[4] + section[5], section[9])):
            name, info, other, shndx, value, size = struct.unpack_from('<IBBHQQ', blob, offset)
            # STO_CUDA_ENTRY (0x10), STT_FUNC (2); outlined helpers are not entries.
            if info & 15 == 2 and other & 0x10 and shndx < count and names[shndx].startswith('.text.'):
                kernels.append(dict(index=index, name=cstring(strings, name), size=size))
    return extent, kernels


def carve_cuda_images(blob):
    """Preserve separately named images when cuobjdump repeats an output name."""
    images, offset = [], 0
    while True:
        offset = blob.find(b'\x7fELF\x02\x01', offset)
        if offset < 0:
            return images
        if cuda_elf(blob[offset:offset + 64]):
            try:
                length, _ = elf_info(blob[offset:])
                images.append((offset, blob[offset:offset + length]))
                offset += length
                continue
            except (ValueError, struct.error, UnicodeDecodeError):
                pass
        offset += 1


def checked_path(value, directory=False):
    path = Path(value).expanduser().resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f'{"目录" if directory else "文件"}不存在：{path}')
    return path


def inspect_binary(binary, workspace, progress=lambda message: None):
    binary = checked_path(binary)
    workspace = Path(workspace).expanduser().resolve()
    if binary.stat().st_size > 1024 ** 3:
        raise ValueError('当前导入上限为 1 GiB；请先提取需要的 cubin')
    project_id = uuid.uuid4().hex[:16]
    root = Path(workspace) / 'projects' / project_id
    inputs, extracted = root / 'input', root / 'images'
    inputs.mkdir(parents=True)
    extracted.mkdir()
    snapshot = inputs / binary.name
    shutil.copyfile(binary, snapshot)
    blob = snapshot.read_bytes()
    project = dict(id=project_id, binary=str(binary), filename=binary.name,
                   sha256=hashlib.sha256(blob).hexdigest(), images=[], warnings=[])
    progress('读取 CUDA 镜像')
    if cuda_elf(blob):
        destination = extracted / 'input.cubin'
        destination.write_bytes(blob)
        cubins = [destination]
    else:
        listing = run([cuda_tool('cuobjdump'), '--list-elf', snapshot])
        names = re.findall(r'ELF file\s+\d+:\s*(.+)', listing)
        if not names:
            raise ValueError('文件中没有可读取的 cubin；仅 PTX 的输入还需要先编译成 cubin')
        if any(Path(name).name != name for name in names):
            raise ValueError('cuobjdump 返回了非文件名的提取目标')
        if len(names) != len(set(names)):
            carved = carve_cuda_images(blob)
            if len(carved) != len(names):
                raise ValueError('多个 CUDA 镜像重名，且含压缩镜像，无法无歧义提取；请提供独立 cubin')
            cubins = []
            for offset, image in carved:
                path = extracted / f'embedded-{offset:x}.cubin'
                path.write_bytes(image)
                cubins.append(path)
        else:
            run([cuda_tool('cuobjdump'), '--extract-elf', 'all', snapshot], cwd=extracted)
            cubins = [extracted / name for name in names]
        # Extract PTX into its own directory. The generator later checks every
        # nonempty embedded line, so names or architecture labels are not proof.
        ptx_dir = root / 'ptx'
        ptx_dir.mkdir()
        try:
            run([cuda_tool('cuobjdump'), '--extract-ptx', 'all', snapshot], cwd=ptx_dir)
        except ValueError as error:
            project['warnings'].append(f'未提取外部 PTX：{error}')
    seen = set()
    for path in cubins:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        _, kernels = elf_info(path.read_bytes())
        if not kernels:
            continue
        progress(f'识别 {path.name}：{len(kernels)} 个 kernel')
        small = min(kernels, key=lambda k: k['size'])
        sample = run([cuda_tool('nvdisasm'), '-c', '-fun', small['index'], path])
        target = re.search(r'\.target\s+(\S+)', sample)
        try:
            demangled = run([cuda_tool('cu++filt')], input='\n'.join(k['name'] for k in kernels) + '\n').splitlines()
        except ValueError:
            demangled = []
        for index, kernel in enumerate(kernels):
            kernel['display'] = demangled[index] if index < len(demangled) else kernel['name']
        project['images'].append(dict(id=f'image-{len(project["images"])}', filename=path.name,
                                      path=str(path), sha256=digest, arch=target[1] if target else 'unknown',
                                      kernels=kernels))
    if not project['images']:
        raise ValueError('没有找到 CUDA kernel 入口（STO_CUDA_ENTRY）')
    save_json(root / 'project.json', project)
    return project


def load_project(workspace, project_id):
    if not re.fullmatch(r'[0-9a-f]{16}', project_id):
        raise ValueError('无效的项目 ID')
    return json.loads((Path(workspace) / 'projects' / project_id / 'project.json').read_text())


def source_manifest(paths, roots, remaps):
    """Resolve only existing paths under allowed roots, or explicit prefix maps.

    Never search by basename and never claim a live file is a build snapshot.
    """
    roots = [checked_path(p, directory=True) for p in roots]
    mappings = [(Path(m['from']), checked_path(m['to'], directory=True)) for m in remaps]
    files = {}
    for debug in sorted(paths):
        original = Path(debug)
        choices = []
        for prefix, local in mappings:
            if original.is_relative_to(prefix):
                candidate = (local / original.relative_to(prefix)).resolve()
                if candidate.is_relative_to(local) and candidate.is_file():
                    choices.append(candidate)
        resolved = original.resolve()
        if original.is_absolute() and resolved.is_file() and any(resolved.is_relative_to(root) for root in roots):
            choices.append(resolved)
        choices = list(dict.fromkeys(choices))
        if len(choices) > 1:
            raise ValueError(f'源码路径有多个匹配，请缩小目录或路径替换范围：{debug}')
        if choices:
            path = choices[0]
            files[debug] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                verified=False, status='用户指定的当前文件；未核对原构建版本')
    return dict(files=files)


def matching_ptx(cubin, candidates):
    raw = elf_section(cubin, '.nv_debug_ptx_txt')
    if raw is None:
        return None
    embedded = raw.replace(b'\0', b'\n').decode('utf-8').splitlines()
    normalize = lambda s: re.sub(r'\s+', '', s)
    expected = [(n, normalize(line)) for n, line in enumerate(embedded) if line.strip()]
    for candidate in candidates:
        lines = Path(candidate).read_text().splitlines()
        if len(lines) == len(embedded) and all(normalize(lines[n]) == value for n, value in expected):
            return Path(candidate)
    return None


def build_report(workspace, project_id, image_id, kernel_index, *, roots=(), remaps=(),
                 manifest_path=None, ptx_path=None, progress=lambda message: None, report_id=None):
    workspace = Path(workspace).expanduser().resolve()
    project = load_project(workspace, project_id)
    image = next((x for x in project['images'] if x['id'] == image_id), None)
    if image is None:
        raise ValueError('CUDA 镜像不存在')
    kernel = next((x for x in image['kernels'] if x['index'] == int(kernel_index)), None)
    if kernel is None:
        raise ValueError('所选镜像中没有这个 kernel')
    cubin = Path(image['path'])
    if hashlib.sha256(cubin.read_bytes()).hexdigest() != image['sha256']:
        raise ValueError('导入的 cubin 已发生变化，请重新导入')
    report_id = report_id or uuid.uuid4().hex[:16]
    if not re.fullmatch(r'[0-9a-f]{16}', report_id):
        raise ValueError('无效的报告 ID')
    out = workspace / 'reports' / report_id
    out.mkdir(parents=True, exist_ok=False)
    nvdisasm = cuda_tool('nvdisasm')
    progress('读取源码行号，匹配指定的源码目录')
    inline = run([nvdisasm, '-c', '-gi', '-fun', kernel['index'], cubin])
    paths = {p for r in line_records(inline).values() for p, _ in r['locations']}
    candidates = [checked_path(ptx_path)] if ptx_path else sorted((workspace / 'projects' / project_id / 'ptx').glob('*.ptx'))
    ptx = matching_ptx(cubin, candidates)
    if ptx_path and ptx is None:
        raise ValueError('指定 PTX 与 cubin 内嵌文本不一致，拒绝拼接')
    if ptx:
        # Some inline source positions survive only in PTX, not SASS line info.
        paths.update(re.findall(r'^\s*\.file\s+\d+\s+"([^"]+)"', ptx.read_text(), re.M))
    if manifest_path:
        manifest = json.loads(checked_path(manifest_path).read_text())
    else:
        manifest = source_manifest(paths, roots, remaps)
    save_json(out / 'source-map.json', manifest)
    progress('生成基本块与源码 / PTX / SASS 索引')
    command = [sys.executable, str(HERE / 'navigator.py'), str(cubin), '--function-index', str(kernel['index']),
               '--output', str(out), '--title', kernel['display'].split('(', 1)[0][:160],
               '--description', f'{project["filename"]} · {image["arch"]} · ELF symbol {kernel["index"]}',
               '--source-map', str(out / 'source-map.json'), '--nvdisasm', nvdisasm]
    if ptx:
        command.extend(['--ptx', str(ptx)])
    run(command)
    save_json(out / 'generate-command.json', command)
    data = json.loads((out / 'navigation.json').read_text())
    result = dict(id=report_id, project=project_id, image=image_id, kernel_index=kernel['index'],
                  arch=image['arch'], kernel=kernel['display'], file=str(out / 'index.html'),
                  url=f'/reports/{report_id}/index.html', download=f'/download/{report_id}',
                  stats=data['validation'], missing_sources=[s['debug_path'] for s in data['correlation']['sources'] if not s['lines']],
                  ptx_available=data['correlation']['ptx']['available'])
    save_json(out / 'report.json', result)
    progress('完成')
    return result
