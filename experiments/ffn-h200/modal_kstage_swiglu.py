"""Serial, bounded BF16 SwiGLU validation and matched full NCU on H200."""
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

BUILD = os.environ.get('SWIGLU_PACKAGE', 'ffn-gemm-swiglu-desc-v1')
PACKAGE = base.ART/'builds'/BUILD
BASELINE = base.ART/'builds/ffn-gemm-v16-desc-pipeline-sass-v2'
image = base.image
if modal.is_local():
    manifest = json.loads((PACKAGE/'patch.json').read_text())
    for name, digest in manifest['libraries'].items():
        assert hashlib.sha256((PACKAGE/name).read_bytes()).hexdigest() == digest
    image = image.add_local_dir(PACKAGE, '/kstage-build', ignore=['*.sass', '*.txt', '*.log'])
    image = image.add_local_dir(PACKAGE, manifest['source_compile_path'], ignore=['*.so', '*.sass', '*.txt', '*.log'])
    image = image.add_local_dir(BASELINE, manifest['baseline_source_compile_path'], ignore=['*.so', '*.sass', '*.txt', '*.log'])


@base.app.function(image=image, gpu='H200', cpu=2, memory=8192, timeout=240,
                   retries=0, max_containers=1, scaledown_window=2, volumes={'/cache': base.cache})
def run_swiglu(label):
    start = time.monotonic()
    out = Path('/cache/kstage-swiglu')/label
    out.mkdir(parents=True, exist_ok=False)
    compiler = Path('/tmp/swiglu-cache-only-nvcc')
    compiler.write_text('#!/bin/sh\nif [ "$#" -eq 1 ] && [ "$1" = "--version" ]; then\nexec /usr/local/cuda/bin/nvcc --version\nfi\necho "GPU compilation disabled" >&2\nexit 97\n')
    compiler.chmod(0o755)
    env = dict(os.environ, DG_JIT_NVCC_COMPILER=str(compiler), DG_JIT_USE_NVRTC='0')
    driver = ['python', '-u', '/experiment/bench_kstage_swiglu.py', '--out', str(out), '--mode']
    report = 'ffn-k256s3-swiglu-bf16-compiler-desc-vs-v16-epi-vs-deepgemm-epi-m2048-d4096-i12288-full-' + label.rsplit('-', 1)[-1]
    commands = [
        ('memcheck', 45, [base.SANITIZER, '--tool', 'memcheck', '--error-exitcode', '97'] + driver + ['sanity']),
        ('synccheck', 35, [base.SANITIZER, '--tool', 'synccheck', '--error-exitcode', '97'] + driver + ['sync']),
        ('racecheck', 55, [base.SANITIZER, '--tool', 'racecheck', '--error-exitcode', '97'] + driver + ['race']),
        ('bench', 60, driver + ['bench']),
        ('ncu', 100, ['/usr/local/cuda/bin/ncu', '--set', 'full', '--clock-control', 'none',
                      '--profile-from-start', 'off', '--kernel-name', 'regex:gemm_kstage|kstage_swiglu_bf16|sm90_fp8_gemm_1d2d',
                      '--launch-count', '12', '--import-source', 'yes', '--source-folders', '/kstage-build,/cache/deepgemm',
                      '--force-overwrite', '-o', str(out/report)] + driver + ['profile'])]
    results, rc = [], 0
    for name, bound, command in commands:
        remaining = 210 - (time.monotonic() - start)
        if remaining <= 1:
            rc = 124
            break
        with (out/f'{name}.log').open('w') as log:
            try:
                rc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=min(bound, remaining)).returncode
            except subprocess.TimeoutExpired:
                rc = 124
                log.write('\nBounded subprocess timeout\n')
        results.append(dict(name=name, command=command, returncode=rc))
        print(name, rc, (out/f'{name}.log').read_text()[-5000:], flush=True)
        base.cache.commit()
        if rc: break
    result = dict(returncode=rc, seconds=time.monotonic()-start, commands=results)
    (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    files = {p.name: dict(size=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
             for p in out.iterdir() if p.is_file()}
    (out/'files.json').write_text(json.dumps(files, indent=2)+'\n')
    base.cache.commit()
    return dict(result, files=files)


@base.app.local_entrypoint()
def swiglu_main(label: str):
    assert re.fullmatch('[a-z0-9-]+', label)
    out = base.ART/'evidence'/label
    out.mkdir(exist_ok=False)
    for name in ('gemm_kstage.cu', 'gemm_kstage.h', 'bench_kstage_swiglu.py', 'modal_kstage_swiglu.py',
                 'prepare_kstage_swiglu.py', 'patch_kstage_v16_schedule.py'):
        shutil.copy2(base.HERE/name, out/name)
    shutil.copy2(PACKAGE/'patch.json', out/'patch.json')
    ledger_path = base.ART/'budget-ledger.json'
    ledger = json.loads(ledger_path.read_text())
    held = sum(c.get('settled_held_usd', c.get('held_usd', c['reserved_usd'])) for c in ledger['calls'])
    reserve = .4
    assert held + reserve <= ledger['ceiling_usd'] <= 28
    row = dict(label=label, app_id=base.app.app_id, build=BUILD, reserved_usd=reserve,
               timeout_seconds=240, mode='swiglu-bf16-full-ncu')
    ledger['calls'].append(row); ledger['all_apps_stopped'] = False
    ledger_path.write_text(json.dumps(ledger, indent=2)+'\n')
    call = run_swiglu.spawn(label)
    (out/'call.json').write_text(json.dumps(dict(call_id=call.object_id, app_id=base.app.app_id), indent=2)+'\n')
    result = call.get(timeout=270)
    (out/'remote-result.json').write_text(json.dumps(result, indent=2)+'\n')
    row.update(seconds=result['seconds'], returncode=result['returncode'],
               held_usd=min(reserve, (result['seconds']+30)*.001305166666666667+.01))
    ledger_path.write_text(json.dumps(ledger, indent=2)+'\n')
    for name, meta in result['files'].items():
        with (out/name).open('wb') as f:
            for chunk in base.cache.read_file(f'kstage-swiglu/{label}/{name}'):
                f.write(chunk)
        assert hashlib.sha256((out/name).read_bytes()).hexdigest() == meta['sha256']
    print('RESULT', result['returncode'], 'seconds', result['seconds'], 'downloaded_files', len(result['files']))
    if result['returncode']:
        raise RuntimeError('Validation failed; timing gated and partial evidence retained')
