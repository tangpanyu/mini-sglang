#!/usr/bin/env python3
"""Local CUDA source/PTX/SASS viewer. Python standard library + CUDA Toolkit."""
import argparse
import json
import mimetypes
import re
import secrets
import threading
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from importer import HERE, build_report, cuda_tool, inspect_binary, load_project

DEFAULT_WORKSPACE = Path.home() / '.cache' / 'sass-viewer'


class Application:
    def __init__(self, workspace):
        self.workspace = Path(workspace).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.token = secrets.token_urlsafe(24)
        self.jobs = {}
        self.work_lock = threading.Lock()  # Bound toolkit work to one task.

    def submit(self, operation):
        job_id = uuid.uuid4().hex[:16]
        record = dict(id=job_id, state='queued', message='等待前一个任务完成')
        self.jobs[job_id] = record

        def work():
            with self.work_lock:
                record.update(state='running', message='开始')
                try:
                    result = operation(lambda message: record.update(message=message))
                    record.update(state='done', result=result, message='完成')
                except Exception as error:
                    record.update(state='error', message=str(error))
                    log = self.workspace / 'errors'
                    log.mkdir(exist_ok=True)
                    (log / f'{job_id}.txt').write_text(traceback.format_exc())

        threading.Thread(target=work, daemon=True).start()
        return dict(job=job_id)

    def projects(self):
        result = []
        for path in sorted((self.workspace / 'projects').glob('*/project.json'), key=lambda p: p.stat().st_mtime, reverse=True)[:30]:
            data = json.loads(path.read_text())
            result.append(dict(id=data['id'], filename=data['filename'], binary=data['binary'],
                               kernels=sum(len(image['kernels']) for image in data['images'])))
        return result


def handler_class(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def send_bytes(self, data, content_type='application/json; charset=utf-8', status=200, attachment=None):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Cache-Control', 'no-store')
            if attachment:
                self.send_header('Content-Disposition', f'attachment; filename="{attachment}"')
            self.end_headers()
            self.wfile.write(data)

        def json(self, data, status=200):
            self.send_bytes(json.dumps(data, ensure_ascii=False).encode(), status=status)

        def valid_host(self):
            host = self.headers.get('Host', '')
            port = self.server.server_port
            return host in (f'127.0.0.1:{port}', f'localhost:{port}')

        def authorized(self):
            origin = self.headers.get('Origin')
            return self.valid_host() and (not origin or origin == f'http://{self.headers.get("Host")}') and secrets.compare_digest(self.headers.get('X-Sass-Token', ''), app.token)

        def do_GET(self):
            if not self.valid_host():
                self.json(dict(error='Invalid Host'), 403)
                return
            path = unquote(urlsplit(self.path).path)
            try:
                if path == '/':
                    page = (HERE / 'app.html').read_text().replace('__TOKEN__', app.token)
                    self.send_bytes(page.encode(), 'text/html; charset=utf-8')
                elif path.startswith('/api/'):
                    if not self.authorized():
                        self.json(dict(error='Invalid local session'), 403)
                        return
                    if path == '/api/config':
                        tools = {}
                        for name in ['nvdisasm', 'cuobjdump', 'cu++filt']:
                            try:
                                tools[name] = cuda_tool(name)
                            except ValueError:
                                tools[name] = None
                        self.json(dict(tools=tools, workspace=str(app.workspace), projects=app.projects()))
                    elif path.startswith('/api/jobs/'):
                        job = app.jobs.get(path.rsplit('/', 1)[-1])
                        self.json(job or dict(error='任务不存在'), 200 if job else 404)
                    elif path.startswith('/api/projects/'):
                        self.json(load_project(app.workspace, path.rsplit('/', 1)[-1]))
                    else:
                        self.json(dict(error='未知 API'), 404)
                elif path.startswith('/reports/'):
                    file = (app.workspace / path.lstrip('/')).resolve()
                    if not file.is_relative_to(app.workspace / 'reports') or not file.is_file():
                        self.json(dict(error='报告文件不存在'), 404)
                        return
                    mime = mimetypes.guess_type(file.name)[0] or 'text/plain'
                    self.send_bytes(file.read_bytes(), mime + '; charset=utf-8')
                elif re.fullmatch(r'/download/[0-9a-f]{16}', path):
                    report_id = path.rsplit('/', 1)[-1]
                    file = app.workspace / 'reports' / report_id / 'index.html'
                    self.send_bytes(file.read_bytes(), 'text/html; charset=utf-8', attachment=f'sass-{report_id}.html')
                else:
                    self.json(dict(error='页面不存在'), 404)
            except (ValueError, OSError, KeyError) as error:
                self.json(dict(error=str(error)), 400)

        def do_POST(self):
            if not self.authorized():
                self.json(dict(error='Invalid local session'), 403)
                return
            try:
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 1024 * 1024 or self.headers.get('Content-Type') != 'application/json':
                    raise ValueError('需要不超过 1 MiB 的 JSON 请求')
                data = json.loads(self.rfile.read(length))
                path = urlsplit(self.path).path
                if path == '/api/inspect':
                    binary = data['binary']
                    self.json(app.submit(lambda progress: inspect_binary(binary, app.workspace, progress)))
                elif path == '/api/build':
                    self.json(app.submit(lambda progress: build_report(
                        app.workspace, data['project'], data['image'], data['kernel'],
                        roots=data.get('roots', []), remaps=data.get('remaps', []),
                        manifest_path=data.get('manifest') or None, ptx_path=data.get('ptx') or None, progress=progress)))
                else:
                    self.json(dict(error='未知 API'), 404)
            except (ValueError, KeyError, TypeError) as error:
                self.json(dict(error=str(error)), 400)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=DEFAULT_WORKSPACE, help='导入镜像和生成报告的目录')
    sub = parser.add_subparsers(dest='command')
    serve = sub.add_parser('serve', help='启动本地网页（默认）')
    serve.add_argument('--port', type=int, default=8765)
    serve.add_argument('--no-open', action='store_true')
    inspect = sub.add_parser('inspect', help='列出 cubin/so 中的架构和 kernel')
    inspect.add_argument('binary')
    build = sub.add_parser('build', help='为已导入项目生成一个离线 HTML')
    build.add_argument('project')
    build.add_argument('--image', default='image-0')
    build.add_argument('--kernel', required=True, type=int, help='inspect 输出的 ELF symbol index')
    build.add_argument('--source-root', action='append', default=[])
    build.add_argument('--remap', action='append', default=[], help='旧目录=本地目录（可重复）')
    build.add_argument('--source-map', help='显式源码快照清单，可沿用既有实验清单')
    build.add_argument('--ptx', help='可选同构建 PTX，自动核对内嵌文本')
    args = parser.parse_args()
    if args.command == 'inspect':
        print(json.dumps(inspect_binary(args.binary, args.workspace), ensure_ascii=False, indent=2))
    elif args.command == 'build':
        remaps = []
        for mapping in args.remap:
            if '=' not in mapping:
                parser.error('--remap 格式为 旧目录=本地目录')
            old, new = mapping.split('=', 1)
            remaps.append(dict(from_=old, to=new))
        remaps = [{'from': m['from_'], 'to': m['to']} for m in remaps]
        result = build_report(args.workspace, args.project, args.image, args.kernel,
                              roots=args.source_root, remaps=remaps,
                              manifest_path=args.source_map, ptx_path=args.ptx)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        app = Application(args.workspace)
        server = ThreadingHTTPServer(('127.0.0.1', getattr(args, 'port', 8765)), handler_class(app))
        url = f'http://127.0.0.1:{server.server_port}'
        print(f'SASS Viewer: {url}', flush=True)
        print(f'Workspace: {app.workspace}', flush=True)
        if not getattr(args, 'no_open', False):
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


if __name__ == '__main__':
    main()
