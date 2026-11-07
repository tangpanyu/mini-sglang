"""Serial, bounded H200 validation and matched M256 front-half profiling."""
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

BUILD=os.environ.get('M256_BUILD','ffn-m256-rotation-v10')
PACKAGE=base.ART/'builds'/BUILD
image=public.image
if modal.is_local():
    info=json.loads((PACKAGE/'build.json').read_text())
    assert info['returncode']==0
    lib=PACKAGE/'libgemm_m256.so'
    assert hashlib.sha256(lib.read_bytes()).hexdigest()==info['sha256'][lib.name]
    assert 'spill stores' not in (PACKAGE/'compile.log').read_text().replace('0 bytes spill stores','')
    image=image.add_local_dir(PACKAGE,'/m256-build',ignore=['*.txt','*.log'])
    image=image.add_local_dir(PACKAGE,str(PACKAGE),ignore=['*.so','*.txt','*.log'])
    busy=base.ART/'builds/ffn-m256-g128-u128-u256-v6'
    bi=json.loads((busy/'build.json').read_text())
    assert hashlib.sha256((busy/'libgemm_m256.so').read_bytes()).hexdigest()==bi['sha256']['libgemm_m256.so']
    image=image.add_local_dir(busy,'/m256-baseline',ignore=['*.txt','*.log'])

@base.app.function(image=image,gpu='H200',cpu=2,memory=8192,timeout=300,retries=0,max_containers=1,scaledown_window=2,volumes={'/cache':base.cache})
def run_m256(label,mode):
    start=time.monotonic();out=Path('/cache/m256-rotation')/label
    out.mkdir(parents=True,exist_ok=False)
    compiler=Path('/tmp/m256-cache-only-nvcc')
    compiler.write_text('#!/bin/sh\nif [ "$#" -eq 1 ] && [ "$1" = "--version" ]; then\nexec /usr/local/cuda/bin/nvcc --version\nfi\necho "GPU compilation disabled" >&2\nexit 97\n');compiler.chmod(0o755)
    env=dict(os.environ,DG_JIT_NVCC_COMPILER=str(compiler),DG_JIT_USE_NVRTC='0',CUTLASS_LIBRARY='/public-cutlass/libcutlass_baseline.so')
    driver=['python','-u','/experiment/bench_m256_rotation.py','--out',str(out),'--mode']
    if mode=='validate':
        commands=[('memcheck',65,[base.SANITIZER,'--tool','memcheck','--error-exitcode','97']+driver+['sanity']),
                  ('synccheck',65,[base.SANITIZER,'--tool','synccheck','--error-exitcode','97']+driver+['sync']),
                  ('racecheck',85,[base.SANITIZER,'--tool','racecheck','--error-exitcode','97']+driver+['race'])]
    elif mode=='confirm':commands=[('bench',110,driver+['bench'])]
    else:
        report='ffn-m256-epilogue-source-head-issue-first-vs-original-fused19-deepgemm-m2048-d4096-i12288-full-'+label.rsplit('-',1)[-1]
        commands=[('bench',110,driver+['bench']),('ncu',140,['/usr/local/cuda/bin/ncu','--set','full','--clock-control','none',
            '--profile-from-start','off','--kernel-name','regex:gemm_m256|gemm_kstage|sm90_fp8_gemm_1d2d|act_and_mul_kernel|device_kernel',
            '--launch-count','6','--import-source','yes','--source-folders','/m256-build,/m256-baseline,/kstage-build,/public-build,/public-cutlass,/cache/deepgemm',
            '--force-overwrite','-o',str(out/report)]+driver+['profile'])]
    results=[];rc=0
    for name,bound,command in commands:
        remaining=275-(time.monotonic()-start)
        if remaining<=1:rc=124;break
        with (out/(name+'.log')).open('w') as log:
            try:rc=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=min(bound,remaining)).returncode
            except subprocess.TimeoutExpired:rc=124;log.write('\nBounded timeout\n')
        results.append(dict(name=name,command=command,returncode=rc))
        print(name,rc,(out/(name+'.log')).read_text()[-6000:],flush=True);base.cache.commit()
        if rc:break
    result=dict(returncode=rc,seconds=time.monotonic()-start,commands=results,build=BUILD)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    files={p.name:dict(size=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in out.iterdir() if p.is_file()}
    (out/'files.json').write_text(json.dumps(files,indent=2)+'\n');base.cache.commit()
    return dict(result,files=files)

@base.app.local_entrypoint()
def m256_main(label:str,mode:str='validate'):
    assert re.fullmatch('[a-z0-9-]+',label) and mode in ('validate','profile','confirm')
    if mode != 'validate':
        validation=base.ART/'evidence'/os.environ.get('M256_VALIDATION','ffn-m256-rotation-validation-02')
        result=json.loads((validation/'remote-result.json').read_text())
        tested=json.loads((validation/'build.json').read_text())
        current=json.loads((PACKAGE/'build.json').read_text())
        assert result['returncode']==0 and len(result['commands'])==3
        assert tested['sha256']['libgemm_m256.so']==current['sha256']['libgemm_m256.so']
    out=base.ART/'evidence'/label;out.mkdir(exist_ok=False)
    for name in ('gemm_m256.cu','m256_rotation.cuh','gemm_kstage.h','bench_m256_rotation.py','modal_m256_rotation.py','tile_order.h'):
        shutil.copy2((PACKAGE if name in ('gemm_m256.cu','m256_rotation.cuh','gemm_kstage.h','tile_order.h') else base.HERE)/name,out/name)
    shutil.copy2(PACKAGE/'build.json',out/'build.json')
    ledger_path=base.ART/'budget-ledger.json';ledger=json.loads(ledger_path.read_text())
    held=sum(c.get('settled_held_usd',c.get('held_usd',c['reserved_usd'])) for c in ledger['calls'])
    reserve=.45
    assert held+reserve<=ledger['ceiling_usd']<=28
    row=dict(label=label,app_id=base.app.app_id,build=BUILD,reserved_usd=reserve,timeout_seconds=300,mode='m256-rotation-'+mode)
    ledger['calls'].append(row);ledger['all_apps_stopped']=False;ledger_path.write_text(json.dumps(ledger,indent=2)+'\n')
    call=run_m256.spawn(label,mode)
    (out/'call.json').write_text(json.dumps(dict(call_id=call.object_id,app_id=base.app.app_id),indent=2)+'\n')
    result=call.get(timeout=330);(out/'remote-result.json').write_text(json.dumps(result,indent=2)+'\n')
    row.update(seconds=result['seconds'],returncode=result['returncode'],held_usd=min(reserve,(result['seconds']+30)*.001305166666666667+.01))
    ledger_path.write_text(json.dumps(ledger,indent=2)+'\n')
    for name,meta in result['files'].items():
        with (out/name).open('wb') as f:
            for chunk in base.cache.read_file(f'm256-rotation/{label}/{name}'):f.write(chunk)
        assert hashlib.sha256((out/name).read_bytes()).hexdigest()==meta['sha256']
    print('RESULT',result['returncode'],'seconds',result['seconds'],'files',len(result['files']))
    if result['returncode']:raise RuntimeError('Validation failed; performance gated, evidence retained')
