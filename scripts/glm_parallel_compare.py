"""Plan (default) or run bounded TP4 vs TP4+EP4 offline throughput on allocated GPUs.

Does not rent GPUs. --execute is explicit; --max-cost-usd covers the caller's
all-resource hourly rate, including a cleanup reserve. No automatic retries.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from glm_subprocess import run_bounded

ROOT = Path(__file__).resolve().parents[1]


def time_budget(max_seconds, max_cost, hourly_rate, cleanup=120):
    if min(max_seconds, max_cost, hourly_rate) <= 0:
        raise ValueError("Time, cost and all-resource hourly rate must be positive")
    seconds = min(max_seconds, int(max_cost / hourly_rate * 3600) - cleanup)
    if seconds <= 0:
        raise ValueError("Budget does not cover the cleanup reserve")
    return seconds


def summarize(tp, ep):
    if tp["status"] != "MEASURED" or ep["status"] != "MEASURED":
        return {"status": "INCOMPLETE_NO_COMPARISON"}
    if (
        tp["workload"] != ep["workload"]
        or tp["checkpoint_config_sha256"] != ep["checkpoint_config_sha256"]
    ):
        raise ValueError("Cannot compare different workloads or checkpoint configurations")
    if [c["concurrency"] for c in tp["cases"]] != [c["concurrency"] for c in ep["cases"]]:
        raise ValueError("Incomplete or reordered measurement cases")
    # Greedy outputs can change near ties. Keep timings but do not turn them
    # into an accepted speedup when the measured workloads diverged.
    same = all(a["generated_ids"] == b["generated_ids"] for a, b in zip(tp["cases"], ep["cases"]))
    numerics_pass = tp.get("all_ranks_numerics_pass", True) and ep.get(
        "all_ranks_numerics_pass", True
    )
    accepted = same and numerics_pass
    return {
        "status": (
            "COMPARISON_COMPLETE"
            if accepted
            else "NUMERICS_FAILED_DIAGNOSTIC_ONLY"
            if not numerics_pass
            else "GENERATION_MISMATCH_DIAGNOSTIC_ONLY"
        ),
        "same_generated_tokens": same,
        "all_ranks_numerics_pass": numerics_pass,
        "scope": "same-checkpoint offline generation, not HTTP serving or model acceptance",
        "cases": [
            {
                "concurrency": a["concurrency"],
                "tp_output_tokens_per_second": a["output_tokens_per_second"],
                "ep_output_tokens_per_second": b["output_tokens_per_second"],
                "tp_latency": a.get("latency"),
                "ep_latency": b.get("latency"),
                "tp_memory_per_rank": a.get("memory_per_rank"),
                "ep_memory_per_rank": b.get("memory_per_rank"),
                "ep_over_tp": b["output_tokens_per_second"] / a["output_tokens_per_second"]
                if accepted
                else None,
            }
            for a, b in zip(tp["cases"], ep["cases"])
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-seconds", type=int, default=1800)
    parser.add_argument("--max-cost-usd", type=float, required=True)
    parser.add_argument(
        "--hourly-cost-usd",
        type=float,
        required=True,
        help="Verified total rate for four GPUs + capped CPU/memory",
    )
    parser.add_argument("--input-tokens", type=int, default=128)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--diagnostic-throughput", action="store_true")
    args = parser.parse_args()
    seconds = time_budget(args.max_seconds, args.max_cost_usd, args.hourly_cost_usd)
    if min(args.input_tokens, args.output_tokens, args.repeats, *args.concurrency) < 1:
        raise ValueError("Workload dimensions must be positive")
    output = args.output.resolve()
    commands = []
    for ep in (1, 4):
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=4",
            str(ROOT / "scripts/glm_parallel_worker.py"),
            "--model",
            str(args.model.resolve()),
            "--output",
            str(output / f"ep{ep}"),
            "--ep-size",
            str(ep),
            "--input-tokens",
            str(args.input_tokens),
            "--output-tokens",
            str(args.output_tokens),
            "--repeats",
            str(args.repeats),
            "--concurrency",
            *map(str, args.concurrency),
        ]
        if ep == 4:
            command.extend(["--reference", str(output / "ep1")])
        if args.diagnostic_throughput:
            command.append("--diagnostic-throughput")
        commands.append(command)
    report = {
        "status": "PLAN_ONLY",
        "combined_timeout_seconds": seconds,
        "cleanup_reserve_seconds": 120,
        "max_cost_usd": args.max_cost_usd,
        "hourly_cost_usd": args.hourly_cost_usd,
        "commands": commands,
        "diagnostic_throughput": args.diagnostic_throughput,
        "note": "Load/JIT/warmup are billed. Strict numerical gate unless diagnostic mode is explicit.",
    }
    if not args.execute:
        print(json.dumps(report, indent=2))
        return 0
    if not (args.model / "config.json").is_file():
        raise ValueError("Use an already downloaded local checkpoint")
    if output.exists():
        raise ValueError("Use a fresh output directory")
    output.mkdir(parents=True)
    fingerprint = hashlib.sha256()
    for path in sorted(
        list((ROOT / "python").rglob("*.py")) + list((ROOT / "scripts").glob("*.py"))
    ):
        fingerprint.update(str(path.relative_to(ROOT)).encode())
        fingerprint.update(path.read_bytes())
    report.update(status="RUNNING", source_sha256=fingerprint.hexdigest(), runs=[])

    def save():
        (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")

    save()
    started = time.monotonic()
    for index, command in enumerate(commands):
        remaining = seconds - (time.monotonic() - started)
        if remaining <= 0:
            report["status"] = "BUDGET_TIME_EXHAUSTED"
            save()
            return 124
        result = run_bounded(command, remaining, ROOT, output / f"run-{index}.log")
        result.pop("output", None)
        report["runs"].append(result)
        report["elapsed_seconds"] = time.monotonic() - started
        report["estimated_cost_usd"] = report["elapsed_seconds"] / 3600 * args.hourly_cost_usd
        if result["returncode"]:
            report["status"] = "STOPPED_NO_RETRY"
            save()
            return result["returncode"]
        save()
    tp, ep = [json.loads((output / f"ep{n}" / "report.json").read_text()) for n in (1, 4)]
    report.update(summarize(tp, ep))
    save()
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "COMPARISON_COMPLETE" or args.diagnostic_throughput else 2


if __name__ == "__main__":
    raise SystemExit(main())
