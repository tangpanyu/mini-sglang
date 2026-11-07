"""One bounded H100 call: validation, matched Graph timing, and full NCU."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import modal
import modal_run as base
import modal_front_half_public as public

BUILD = 'ffn-m256-g128-u128-u256-v6'
PACKAGE = base.ART/'builds'/BUILD
app = modal.App('minisgl-ffn-h100')
image = public.image
if modal.is_local():
    info = json.loads((PACKAGE/'build.json').read_text())
    assert info['returncode'] == 0
    for name, digest in info['sha256'].items():
        assert hashlib.sha256((PACKAGE/name).read_bytes()).hexdigest() == digest, name
    image = image.add_local_dir(PACKAGE, '/m256-build', ignore=['*.txt', '*.log'])
    image = image.add_local_dir(PACKAGE, str(PACKAGE), ignore=['*.so', '*.txt', '*.log'])


@app.function(image=image, gpu='H100', cpu=2, memory=8192, timeout=300,
              retries=0, max_containers=1, scaledown_window=2, volumes={'/cache': base.cache})
def run_h100(label, confirm=False):
    start = time.monotonic()
    out = Path('/cache/h100-front-half')/label
    out.mkdir(parents=True, exist_ok=False)
    (out/'nvidia-smi.txt').write_text(subprocess.check_output(['nvidia-smi', '-q'], text=True))
    compiler = Path('/tmp/h100-cache-only-nvcc')
    compiler.write_text('#!/bin/sh\nif [ "$#" -eq 1 ] && [ "$1" = "--version" ]; then\nexec /usr/local/cuda/bin/nvcc --version\nfi\necho "GPU compilation disabled" >&2\nexit 97\n')
    compiler.chmod(0o755)
    env = dict(os.environ, DG_JIT_NVCC_COMPILER=str(compiler), DG_JIT_USE_NVRTC='0')
    driver = ['python', '-u', '/experiment/bench_h100_front_half.py', '--out', str(out), '--mode']
    commands = []
    if not confirm:
        for tool in ('memcheck', 'synccheck', 'racecheck'):
            commands.append((tool, 60, [base.SANITIZER, '--tool', tool, '--error-exitcode', '97']+driver+['sanity']))
    commands.append(('bench', 70, driver+['bench']))
    if not confirm:
        report = 'ffn-m256-v6-vs-deepgemm-vllm-h100-m2048-d4096-i12288-full-'+label.rsplit('-', 1)[-1]
        commands.append(('ncu', 120, ['/usr/local/cuda/bin/ncu', '--set', 'full',
            '--clock-control', 'none', '--profile-from-start', 'off', '--import-source', 'yes',
            '--source-folders', '/m256-build,/public-build,/cache/deepgemm',
            '--force-overwrite', '-o', str(out/report)]+driver+['profile']))
    results, rc = [], 0
    for name, bound, command in commands:
        remaining = 275-(time.monotonic()-start)
        if remaining <= 1:
            rc = 124
            break
        logpath = out/(name+'.log')
        with logpath.open('w') as log:
            try:
                rc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=min(bound, remaining)).returncode
            except subprocess.TimeoutExpired:
                rc = 124
                log.write('\nBounded timeout\n')
        if name in ('memcheck', 'synccheck', 'racecheck') and (out/'sanity.json').exists():
            shutil.copy2(out/'sanity.json', out/(name+'.json'))
        results.append(dict(name=name, returncode=rc, command=command))
        print(name, rc, logpath.read_text()[-4500:], flush=True)
        base.cache.commit()
        if rc:
            break
    result = dict(returncode=rc, seconds=time.monotonic()-start, commands=results, build=BUILD,
                  gpu='H100', deepgemm_commit=base.DG_COMMIT)
    (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    files = {p.name: dict(size=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
             for p in out.iterdir() if p.is_file()}
    (out/'files.json').write_text(json.dumps(files, indent=2)+'\n')
    base.cache.commit()
    return dict(result, files=files)


@app.local_entrypoint()
def main(label: str, confirm: bool = False):
    assert re.fullmatch('[a-z0-9-]+', label)
    if confirm:
        previous = base.ART/'evidence/ffn-m256-v6-vs-deepgemm-vllm-h100-m2048-d4096-i12288-full-01'
        tested = json.loads((previous/'remote-result.json').read_text())
        assert tested['returncode'] == 0
        assert [c['name'] for c in tested['commands'][:3]] == ['memcheck', 'synccheck', 'racecheck']
        assert json.loads((previous/'build.json').read_text())['sha256'] == info['sha256']
    out = base.ART/'evidence'/label
    out.mkdir(exist_ok=False)
    for name in ('gemm_m256.cu', 'gemm_kstage.h', 'tile_order.h', 'build.json'):
        shutil.copy2(PACKAGE/name, out/name)
    for name in ('bench_h100_front_half.py', 'modal_h100_front_half.py', 'bench_m256_front_half.py',
                 'bench.py', 'bench_gemm_kstage.py', 'bench_front_half_public.py'):
        shutil.copy2(base.HERE/name, out/name)
    ledger_path = base.ART/'budget-ledger.json'
    ledger = json.loads(ledger_path.read_text())
    held = sum(c.get('settled_held_usd', c.get('held_usd', c['reserved_usd'])) for c in ledger['calls'])
    reserve = .4
    assert held+reserve <= ledger['ceiling_usd'] <= 28
    row = dict(label=label, app_id=app.app_id, build=BUILD, gpu='H100', reserved_usd=reserve,
               timeout_seconds=300, mode='h100-front-half-confirm' if confirm else 'h100-front-half-full')
    ledger['calls'].append(row)
    ledger['all_apps_stopped'] = False
    ledger_path.write_text(json.dumps(ledger, indent=2)+'\n')
    call = run_h100.spawn(label, confirm)
    (out/'call.json').write_text(json.dumps(dict(call_id=call.object_id, app_id=app.app_id), indent=2)+'\n')
    result = call.get(timeout=330)
    (out/'remote-result.json').write_text(json.dumps(result, indent=2)+'\n')
    row.update(seconds=result['seconds'], returncode=result['returncode'],
               held_usd=min(reserve, (result['seconds']+30)*.00114096+.01))
    ledger_path.write_text(json.dumps(ledger, indent=2)+'\n')
    for name, meta in result['files'].items():
        with (out/name).open('wb') as f:
            for chunk in base.cache.read_file(f'h100-front-half/{label}/{name}'):
                f.write(chunk)
        assert hashlib.sha256((out/name).read_bytes()).hexdigest() == meta['sha256'], name
    print('RESULT', result['returncode'], 'seconds', result['seconds'], 'files', len(result['files']))
    if result['returncode']:
        raise RuntimeError('H100 run failed; partial evidence retained')
