"""Correctness only: FP32 TP partials, including tensors above the scratch size."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank, size, init):
    from minisgl.kernel import init_pynccl

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", rank=rank, world_size=size, init_method=init, timeout=timedelta(seconds=90)
    )
    try:
        comm = init_pynccl(
            tp_rank=rank, tp_size=size, tp_cpu_group=dist.group.WORLD, max_size_bytes=64
        )
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            # The small tensor fits in scratch; the large one uses the direct path.
            for count in (8, 67):
                x = torch.arange(count, device=f"cuda:{rank}", dtype=dtype) + rank
                expected = x.float().sub(rank).mul(size).add(size * (size - 1) / 2).to(dtype)
                comm.all_reduce(x, "sum")
                torch.testing.assert_close(x, expected, rtol=0, atol=0)
            src = torch.full((7,), rank + 0.5, device=f"cuda:{rank}", dtype=dtype)
            dst = torch.empty(7 * size, device=src.device, dtype=dtype)
            comm.all_gather(dst, src)
            expected = (torch.arange(size, device=src.device, dtype=dtype) + 0.5).repeat_interleave(
                7
            )
            torch.testing.assert_close(dst, expected, rtol=0, atol=0)
        torch.cuda.synchronize()
        del comm
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NCCL requires CUDA")
def test_pynccl_floating_types(tmp_path):
    size = min(2, torch.cuda.device_count())
    mp.spawn(_worker, args=(size, (tmp_path / "init").as_uri()), nprocs=size, join=True)
