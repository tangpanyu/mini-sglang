"""Deterministic GLM fixtures and actual MiniSGL scheduler functional checks."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="artifacts/glm/tiny")
    parser.add_argument("--create-fixture", action="store_true")
    parser.add_argument("--backend", choices=["reference", "native", "auto"], default="auto")
    parser.add_argument("--cache", choices=["radix", "naive"], default="radix")
    parser.add_argument("--output")
    parser.add_argument("--logits-output")
    args = parser.parse_args()
    if args.create_fixture:
        from minisgl.models.glm_weight import create_glm_fixture

        create_glm_fixture(args.model_dir)
        print(f"Fixture written to {args.model_dir}")
        return
    import torch
    from minisgl.core import SamplingParams, get_global_ctx
    from minisgl.llm import LLM
    from minisgl.scheduler.prefill import ChunkedReq

    llm = LLM(
        args.model_dir,
        attention_backend=args.backend,
        cache_type=args.cache,
        max_running_req=4,
        num_page_override=2048,
        max_seq_len_override=512,
        max_extend_tokens=128,
        cuda_graph_max_bs=0,
        use_pynccl=False,
        max_mamba_cache_size=12,
    )
    try:
        trace = {}
        forward = llm.engine.model.forward

        def recorded_forward():
            logits = forward()
            for i, req in enumerate(get_global_ctx().batch.reqs):
                if not isinstance(req, ChunkedReq):
                    trace.setdefault(req.uid, []).append(logits[i].detach().float().cpu().clone())
            return logits

        llm.engine.model.forward = recorded_forward
        params = SamplingParams(max_tokens=4, ignore_eos=True)
        prefix = [2 + i % 200 for i in range(128)]
        branch = prefix[:64] + [300, 301, 302, 303, 304]
        llm.generate([prefix], params)
        trace.clear()
        first = llm.generate([branch], params)
        first_logits = torch.stack(trace[0])
        trace.clear()
        second = llm.generate([branch, branch[:-1] + [305]], params)
        second_logits = torch.stack(trace[0])
        torch.testing.assert_close(first_logits, second_logits, rtol=0.03, atol=0.015)
        assert first[0]["token_ids"] == second[0]["token_ids"], (
            "Cache restore changed greedy tokens"
        )
        assert all(len(x["token_ids"]) == 4 for x in first + second)
        llm.cache_manager.check_integrity()
        hits = llm.cache_manager.hits
        if args.cache == "radix":
            assert hits == [0, 0, 64, 64], hits
        else:
            assert hits == [0, 0, 0, 0], hits
        hits = list(hits)
        saved = llm.engine.model.forward

        def fail():
            raise RuntimeError("injected model failure")

        llm.engine.model.forward = fail
        try:
            llm.generate([branch], params)
        except RuntimeError as error:
            assert str(error) == "injected model failure"
        else:
            raise AssertionError("Failure injection did not run")
        finally:
            llm.engine.model.forward = saved
        llm.cache_manager.check_integrity()
        assert llm.table_manager.available_size == 4
        assert not llm.cache_manager.active
        # EOS is a configured token ID; use this fixture's first greedy choice
        # so the stop condition is guaranteed to execute in every backend.
        previous_eos = llm.eos_token_ids
        llm.eos_token_ids = {first[0]["token_ids"][0]}
        eos = llm.generate([branch], SamplingParams(max_tokens=4, ignore_eos=False))
        assert len(eos[0]["token_ids"]) == 1
        llm.eos_token_ids = previous_eos
        lengths = [1, 3, 4, 5, 63, 64, 65, 127, 128, 129]
        mixed = llm.generate(
            [[2 + i % 200 for i in range(n)] for n in lengths],
            SamplingParams(max_tokens=2, ignore_eos=True),
        )
        assert len(mixed) == len(lengths) and all(len(x["token_ids"]) == 2 for x in mixed)
        llm.cache_manager.check_integrity()
        assert llm.table_manager.available_size == 4 and not llm.cache_manager.active
        if args.logits_output:
            torch.save({"first": first_logits, "second": second_logits}, args.logits_output)
        result = {
            "backend": llm.engine.model.backend,
            "cache": args.cache,
            "cache_hits": hits,
            "first": first,
            "second": second,
            "eos_stop": "PASS",
            "mixed_lengths": lengths,
            "status": "PASS",
        }
        if args.output:
            Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
    finally:
        llm.shutdown()


if __name__ == "__main__":
    main()
