"""Original token-KV path: two requests, repeat-prefix reuse and clean retirement.

Use MINISGL_DISABLE_OVERLAP_SCHEDULING=1 for eager, unset it for overlap.
This is a lifecycle smoke test, not a numerical baseline for dummy weights.
"""

import argparse
import json

from minisgl.core import SamplingParams
from minisgl.llm import LLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dummy", action="store_true")
    args = parser.parse_args()
    llm = LLM(
        args.model,
        use_dummy_weight=args.dummy,
        max_running_req=2,
        num_page_override=512,
        max_seq_len_override=256,
        max_extend_tokens=64,
        cuda_graph_max_bs=0,
        use_pynccl=False,
    )
    try:
        prompts = [[2, 3, 4, 5, 6], [2, 3, 4, 5, 7]]
        params = SamplingParams(max_tokens=8, ignore_eos=True)
        first = llm.generate(prompts, params)
        repeat = llm.generate(prompts, params)
        assert [len(x["token_ids"]) for x in first] == [8, 8]
        assert repeat == first
        assert not llm.cache_manager.active and llm.table_manager.available_size == 2
        llm.cache_manager.check_integrity()
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "model": args.model,
                    "dummy": args.dummy,
                    "first": first,
                    "repeat": repeat,
                }
            )
        )
    finally:
        llm.shutdown()


if __name__ == "__main__":
    main()
