"""One bounded H200 call; validation precedes instruction timing."""
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

import modal
import modal_run as base

BUILD = os.environ.get('INSTRUCTION_PROBE_BUILD', 'instruction-latency-sm90a-v5')
PACKAGE = base.ART / 'builds' / BUILD
image = base.image
if modal.is_local():
    metadata = json.loads((PACKAGE / 'build.json').read_text())
    for name in ('instruction_probe', 'instruction_probe.cu', 'cases.json', 'sass-summary.json'):
        assert hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest() == metadata['sha256'][name]
    image = image.add_local_dir(PACKAGE, '/instruction-probe')


@base.app.function(image=image, gpu='H200', cpu=2, memory=4096, timeout=240,
                   retries=0, max_containers=1, scaledown_window=2,
                   volumes={'/cache': base.cache})
def run_probe(label):
    start = time.monotonic()
    out = Path('/cache/instruction-probe') / label
    out.mkdir(parents=True, exist_ok=False)
    exe = '/instruction-probe/instruction_probe'
    commands = [(tool, [base.SANITIZER, '--tool', tool, '--error-exitcode', '97', exe, '--smoke'])
                for tool in ('memcheck', 'synccheck', 'racecheck')]
    commands.append(('timing', [exe]))
    results = []
    for name, cmd in commands:
        bound = min(55, 215 - (time.monotonic() - start))
        if bound <= 0:
            results.append(dict(name=name, returncode=124)); break
        output = out / ('samples.csv' if name == 'timing' else name + '.out')
        with output.open('w') as stdout, (out / (name + '.log')).open('w') as stderr:
            try:
                rc = subprocess.run(cmd, stdout=stdout, stderr=stderr, timeout=bound).returncode
            except subprocess.TimeoutExpired:
                rc = 124
        results.append(dict(name=name, command=cmd, returncode=rc))
        print(name, rc, (out / (name + '.log')).read_text()[-2000:], flush=True)
        base.cache.commit()
        if rc: break
    info = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,clocks.sm,clocks.mem,power.limit',
                           '--format=csv'], text=True, capture_output=True, timeout=10)
    (out / 'gpu.txt').write_text(info.stdout + info.stderr)
    result = dict(build=BUILD, commands=results, returncode=results[-1]['returncode'],
                  seconds=time.monotonic() - start)
    (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    files = {p.name: dict(size=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
             for p in out.iterdir() if p.is_file()}
    base.cache.commit()
    return dict(result, files=files)


@base.app.local_entrypoint()
def instruction_main(label: str):
    assert re.fullmatch('[a-z0-9-]+', label)
    out = base.ART / 'evidence' / label
    out.mkdir(exist_ok=False)
    for name in ('build.json', 'cases.json', 'sass-summary.json'):
        (out / name).write_bytes((PACKAGE / name).read_bytes())
    ledger_path = base.ART / 'budget-ledger.json'
    ledger = json.loads(ledger_path.read_text())
    held = sum(c.get('settled_held_usd', c.get('held_usd', c['reserved_usd'])) for c in ledger['calls'])
    reserve = 0.40
    assert held + reserve <= ledger['ceiling_usd'] <= 28
    row = dict(label=label, app_id=base.app.app_id, build=BUILD, reserved_usd=reserve,
               timeout_seconds=240, mode='instruction-latency')
    ledger['calls'].append(row)
    ledger['all_apps_stopped'] = False
    ledger_path.write_text(json.dumps(ledger, indent=2) + '\n')
    call = run_probe.spawn(label)
    (out / 'call.json').write_text(json.dumps(dict(call_id=call.object_id, app_id=base.app.app_id), indent=2))
    result = call.get(timeout=270)
    (out / 'remote-result.json').write_text(json.dumps(result, indent=2) + '\n')
    row.update(seconds=result['seconds'], returncode=result['returncode'],
               held_usd=min(reserve, (result['seconds'] + 30) * .001305166666666667 + .01))
    ledger_path.write_text(json.dumps(ledger, indent=2) + '\n')
    for name, meta in result['files'].items():
        with (out / name).open('wb') as f:
            for chunk in base.cache.read_file(f'instruction-probe/{label}/{name}'):
                f.write(chunk)
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == meta['sha256']
    print('RESULT', result['returncode'], result['seconds'], len(result['files']))
    if result['returncode']:
        raise RuntimeError('Probe failed; evidence retained, no automatic retry')
