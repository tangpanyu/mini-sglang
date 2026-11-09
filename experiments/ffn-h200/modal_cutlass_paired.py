"""Single bounded H200 call for the paired CUTLASS SwiGLU experiment."""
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

BUILD = base.ART / 'builds' / os.environ.get('PAIRED_BUILD', 'cutlass-paired-swiglu-m128-v4')
BUILD_M256 = base.ART / 'builds' / os.environ.get('PAIRED_BUILD_M256', 'cutlass-paired-swiglu-m256-v4')
if modal.is_local():
    for build in (BUILD, BUILD_M256):
        meta = json.loads((build / 'build.json').read_text())
        assert meta['returncode'] == 0
        assert hashlib.sha256((build / 'libcutlass_paired.so').read_bytes()).hexdigest() == meta['sha256']
image = (public.image.add_local_dir(BUILD, '/paired-build', ignore=['*.log', '*.sass'])
         .add_local_dir(BUILD_M256, '/paired-build-m256', ignore=['*.log', '*.sass']))


@base.app.function(image=image, gpu='H200', cpu=2, memory=8192, timeout=165,
                   retries=0, max_containers=1, scaledown_window=2, volumes={'/cache': base.cache})
def run_paired(label):
    start = time.monotonic()
    out = Path('/cache/cutlass-paired') / label
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PAIRED_LIBRARY='/paired-build/libcutlass_paired.so',
               PAIRED_LIBRARY_M256='/paired-build-m256/libcutlass_paired.so',
               CUTLASS_LIBRARY='/public-cutlass/libcutlass_baseline.so',
               DG_JIT_USE_NVRTC='0', DG_PRINT_CONFIGS='1')
    driver = ['python', '-u', '/experiment/bench_cutlass_paired.py', '--out', str(out)]
    commands = [
        ('sanity', 35, driver + ['--mode', 'sanity']),
        ('memcheck', 45, [base.SANITIZER, '--tool', 'memcheck', '--error-exitcode', '97'] +
                          driver + ['--mode', 'sanity']),
        ('racecheck', 50, [base.SANITIZER, '--tool', 'racecheck', '--error-exitcode', '97'] +
                           driver + ['--mode', 'sanity', '--variants', '1,3']),
        ('synccheck', 40, [base.SANITIZER, '--tool', 'synccheck', '--error-exitcode', '97'] +
                           driver + ['--mode', 'sanity', '--variants', '1,3']),
        ('bench', 65, driver + ['--mode', 'bench']),
    ]
    results = []
    rc = 0
    for name, bound, command in commands:
        remaining = 155 - (time.monotonic() - start)
        if remaining <= 2:
            rc = 124
            break
        with (out / f'{name}.log').open('w') as log:
            try:
                rc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=min(bound, remaining)).returncode
            except subprocess.TimeoutExpired:
                rc = 124
                log.write('\nBounded subprocess timeout\n')
        results.append({'name': name, 'returncode': rc})
        print(name, 'rc', rc, (out/f'{name}.log').read_text()[-2500:], flush=True)
        base.cache.commit()
        if rc:
            break
    result = {'returncode': rc, 'seconds': time.monotonic() - start, 'commands': results}
    (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    files = {p.name: {'size': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
             for p in out.iterdir() if p.is_file()}
    base.cache.commit()
    return {'result': result, 'files': files}


@base.app.local_entrypoint()
def paired_main(label: str):
    assert re.fullmatch('[a-z0-9-]+', label)
    assert os.environ.get('PUBLIC_BUILD') == 'sglang-swiglu-pdl-v1'
    # Other jobs may have started since the FFN ledger snapshot.  Do not start
    # another cloud task until every other app has actually stopped.
    listed = subprocess.run(['/home/tpy/miniconda3/envs/mini-sglang/bin/modal', 'app', 'list', '--json'],
                            check=True, capture_output=True, text=True, timeout=15, env=os.environ)
    active = [a for a in json.loads(listed.stdout) if a['app_id'] != base.app.app_id
              and (a['state'] != 'stopped' or int(a['tasks']))]
    if active:
        raise RuntimeError('Other cloud apps are active: ' + str([(a['app_id'], a['state']) for a in active]))
    out = base.ART / 'evidence' / label
    out.mkdir(exist_ok=False)
    for name in ('cutlass_paired_swiglu.cu', 'bench_cutlass_paired.py', 'modal_cutlass_paired.py'):
        shutil.copy2(base.HERE/name, out/name)
    override = base.HERE/'cutlass_overrides/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp'
    shutil.copy2(override, out/override.name)
    shutil.copy2(BUILD/'build.json', out/'build.json')
    shutil.copy2(BUILD_M256/'build.json', out/'build-m256.json')
    ledger_path = base.ART/'budget-ledger.json'
    ledger = json.loads(ledger_path.read_text())
    held = sum(c.get('settled_held_usd', c.get('held_usd', c['reserved_usd'])) for c in ledger['calls'])
    reserve = .27
    assert ledger.get('all_apps_stopped') and held + reserve <= ledger['ceiling_usd'] <= 28
    row = {'label': label, 'app_id': base.app.app_id, 'build': [BUILD.name, BUILD_M256.name], 'gpu': 'H200',
           'reserved_usd': reserve, 'timeout_seconds': 165, 'mode': 'paired-cutlass-validate-bench'}
    ledger['calls'].append(row)
    ledger['all_apps_stopped'] = False
    ledger_path.write_text(json.dumps(ledger, indent=2)+'\n')
    call = run_paired.spawn(label)
    (out/'call.json').write_text(json.dumps({'call_id': call.object_id, 'app_id': base.app.app_id}, indent=2)+'\n')
    result = call.get(timeout=190)
    (out/'remote-result.json').write_text(json.dumps(result, indent=2)+'\n')
    row.update(seconds=result['result']['seconds'], returncode=result['result']['returncode'],
               held_usd=min(reserve, (result['result']['seconds']+30)*.001305166666666667+.01))
    ledger_path.write_text(json.dumps(ledger, indent=2)+'\n')
    for name, meta in result['files'].items():
        with (out/name).open('wb') as f:
            for chunk in base.cache.read_file(f'cutlass-paired/{label}/{name}'):
                f.write(chunk)
        assert hashlib.sha256((out/name).read_bytes()).hexdigest() == meta['sha256']
    print('RESULT', result['result']['returncode'], 'seconds', result['result']['seconds'], flush=True)
    if result['result']['returncode']:
        raise RuntimeError('Validation failed; later timing was gated and evidence retained')
