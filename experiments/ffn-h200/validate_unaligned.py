"""Verify byte alignment fallback against the original FFN, including CUDA Graph."""
import json
import os
from pathlib import Path
import torch
from bench import Kernels, inputs

m,d,n = 129,256,384
tensors,_,_ = inputs(m,d,n,seed=4821)
base=Kernels(os.environ['FFN_PREVIOUS_LIBRARY'])
new=Kernels()
expected=torch.empty(m,n,device='cuda',dtype=torch.float8_e4m3fn)
expected_scale=torch.empty(m,n//128,device='cuda')
base.fused(tensors,expected,expected_scale,3)
raw=torch.full((m*n+3,),0x55,dtype=torch.uint8,device='cuda')
out=raw[1:1+m*n].view(torch.float8_e4m3fn).reshape(m,n)
assert out.data_ptr()%2 == 1
scale=torch.empty_like(expected_scale)
for variant in range(new.variant_count):
    raw.fill_(0x55)
    new.fused(tensors,out,scale,variant)
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.uint8),expected.view(torch.uint8)), ('output',variant)
    assert torch.equal(scale,expected_scale), ('scale',variant)
    assert raw[0].item()==0x55 and bool((raw[1+m*n:] == 0x55).all()), ('canary',variant)
graph=torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    new.fused(tensors,out,scale,3)
raw[1:1+m*n].zero_()
graph.replay()
torch.cuda.synchronize()
assert torch.equal(out.view(torch.uint8),expected.view(torch.uint8))
assert torch.equal(scale,expected_scale)
result={'status':'pass','shape':[m,d,n],'alignment':'odd','variants':new.variant_count,'graph':'pass'}
Path('/tmp/profile.unaligned.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
