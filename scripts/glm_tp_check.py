"""Same-checkpoint TP logits/state checks; no benchmark or timing loop."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from minisgl.models.glm5_flash import Glm5FlashForCausalLM
from minisgl.models.glm_config import GlmConfig
from minisgl.models.glm_weight import create_glm_fixture, load_glm_weights


def evaluate(model, ids, chunks, backend):
    from types import SimpleNamespace

    from minisgl.kvcache.glm_pool import GlmPool

    device = next(model.parameters()).device
    pool = GlmPool(model.config, len(ids) + 8, 1, device, torch.bfloat16, model.tp_size)
    state = pool.allocate()
    # Deliberately non-contiguous physical token locations.
    table = torch.randperm(len(ids) + 8, generator=torch.Generator().manual_seed(17)).to(device)[
        None
    ]
    outputs = []
    start = 0
    for length in chunks:
        end = start + length
        req = SimpleNamespace(
            kv=state, cached_len=start, device_len=end, extend_len=length, table_idx=0
        )
        pool.reserve_groups(state, end)
        outputs.append(
            model.forward_tokens(
                ids[start:end].to(device), [req], pool, table, table[0, start:end], backend
            )
        )
        start = end
    assert start == len(ids)
    return {
        "logits": torch.cat(outputs).cpu(),
        "recurrent": pool.recurrent[:, 0].cpu(),
        "conv": pool.conv[:, 0].cpu(),
        "index": pool.index_keys[:, state.index_slots].cpu(),
    }


@torch.inference_mode()
def worker(rank, size, init, directory, reference, backend, cpu):
    torch.set_num_threads(1)
    device = "cpu" if cpu else f"cuda:{rank}"
    if not cpu:
        torch.cuda.set_device(rank)
    dist.init_process_group("gloo" if cpu else "nccl", init_method=init, rank=rank, world_size=size)
    try:
        c = GlmConfig.from_hf(json.loads(Path(directory, "config.json").read_text()))
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            model = Glm5FlashForCausalLM(c, rank, size)
        load_glm_weights(model, directory, device)
        baseline = torch.load(reference, weights_only=True)
        actual = evaluate(model, baseline["ids"], baseline["chunks"], backend)
        torch.testing.assert_close(actual["logits"], baseline["logits"], rtol=0.06, atol=0.03)
        heads = c.linear_num_heads // size
        torch.testing.assert_close(
            actual["recurrent"],
            baseline["recurrent"][:, rank * heads : (rank + 1) * heads],
            rtol=0.06,
            atol=0.006,
        )
        conv = baseline["conv"].reshape(
            -1, 3, c.linear_num_heads, c.linear_head_dim, c.short_conv_kernel_size - 1
        )
        expected = conv[:, :, rank * heads : (rank + 1) * heads].flatten(1, 3)
        torch.testing.assert_close(actual["conv"], expected, rtol=0.06, atol=0.03)
        torch.testing.assert_close(actual["index"], baseline["index"], rtol=0.06, atol=0.03)
        if rank == 0:
            print(
                json.dumps(
                    {
                        "tp": size,
                        "backend": backend,
                        "status": "PASS",
                        "max_logit_error": (actual["logits"] - baseline["logits"])
                        .abs()
                        .max()
                        .item(),
                    }
                ),
                flush=True,
            )
    finally:
        dist.destroy_process_group()


@torch.inference_mode()
def scheduler_worker(rank, size, directory, reference):
    from minisgl.core import SamplingParams
    from minisgl.distributed import DistributedInfo
    from minisgl.llm import LLM

    llm = LLM(
        directory,
        tp_info=DistributedInfo(rank, size),
        attention_backend="native",
        max_running_req=2,
        num_page_override=1024,
        max_seq_len_override=256,
        max_extend_tokens=64,
        cuda_graph_max_bs=0,
        use_pynccl=False,
        max_mamba_cache_size=6,
    )
    try:
        prompts = [list(range(2, 67)), list(range(2, 66)) + [100]]
        params = SamplingParams(max_tokens=4, ignore_eos=True)
        first = llm.generate(prompts, params)
        second = llm.generate(prompts, params)
        assert first == second
        assert all(len(x["token_ids"]) == 4 for x in first)
        llm.cache_manager.check_integrity()
        assert llm.cache_manager.hits[-2:] == [64, 64]
        if size == 1:
            Path(reference).write_text(json.dumps(first))
        else:
            assert first == json.loads(Path(reference).read_text())
        if rank == 0:
            print(json.dumps({"tp": size, "scheduler": "PASS", "generation": first}), flush=True)
    finally:
        llm.shutdown()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--sizes", default="2,8")
    parser.add_argument("--backend", choices=["reference", "native"], default="native")
    parser.add_argument("--scheduler-only", action="store_true")
    args = parser.parse_args()
    if args.cpu:
        args.backend = "reference"
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.bfloat16)
    with tempfile.TemporaryDirectory(prefix="glm-tp-") as directory:
        model = create_glm_fixture(directory)
        if not args.cpu:
            model = model.cuda(0)
        ids = torch.arange(65) % model.config.vocab_size
        chunks = [63, 1, 1]
        baseline = evaluate(model, ids, chunks, "reference")
        baseline.update(ids=ids, chunks=chunks)
        reference = str(Path(directory, "baseline.pt"))
        torch.save(baseline, reference)
        del model
        if not args.cpu:
            torch.cuda.empty_cache()
        for size in [] if args.scheduler_only else map(int, args.sizes.split(",")):
            init = "file://" + str(Path(directory, f"dist-{size}"))
            mp.spawn(
                worker,
                args=(size, init, directory, reference, args.backend, args.cpu),
                nprocs=size,
                join=True,
            )
        if not args.cpu:
            scheduler_reference = str(Path(directory, "scheduler-tp1.json"))
            for size in [1, *map(int, args.sizes.split(","))]:
                mp.spawn(
                    scheduler_worker,
                    args=(size, directory, scheduler_reference),
                    nprocs=size,
                    join=True,
                )


if __name__ == "__main__":
    main()
