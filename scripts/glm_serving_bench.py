"""Short, bounded streaming measurements; no cloud allocation or model imports."""

import asyncio
import hashlib
import json
import statistics
import time

import httpx
from glm_latency import latency_summary


async def request_tokens(client, url, input_ids, output_tokens, request_id, origin):
    started = time.perf_counter()
    times, ids = [], []
    finished, done = False, False
    payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "max_new_tokens": output_tokens,
            "ignore_eos": True,
            "temperature": 0.0,
        },
        "stream": True,
    }
    async with client.stream("POST", url + "/generate", json=payload) as response:
        response.raise_for_status()
        # aiter_lines handles UTF-8 and arbitrary TCP chunk boundaries. The
        # timestamp belongs to the parsed SSE event, including empty text tokens.
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                done = True
                break
            received = time.perf_counter() - started
            event = json.loads(line[6:])
            meta = event["meta_info"]
            if finished or meta["completion_tokens"] != len(ids) + 1:
                raise ValueError("Missing, duplicated, or post-finish token event")
            token = event["token_id"]
            if type(token) is not int or token < 0:
                raise ValueError("Invalid generated token ID")
            ids.append(token)
            times.append(received)
            finished = meta["finished"]
    if not done or not finished or len(ids) != output_tokens:
        raise ValueError(f"Incomplete response: {len(ids)}/{output_tokens} output tokens")
    intervals = [b - a for a, b in zip(times, times[1:])]
    return {
        "request_id": request_id,
        "start_seconds": started - origin,
        "input_tokens": len(input_ids),
        "input_sha256": hashlib.sha256(json.dumps(input_ids).encode()).hexdigest(),
        "output_ids": ids,
        "token_seconds": times,
        "ttft_seconds": times[0],
        "e2e_seconds": times[-1],
        "http_done_seconds": time.perf_counter() - started,
        "tpot_seconds": statistics.mean(intervals) if intervals else None,
        "itl_seconds": intervals,
    }


def steady_window(requests, concurrency, burn_in=4):
    """Common decode window, ending before any request leaves the batch.

    Only applies to one synchronized wave (N=C). Check that all rank-aligned
    token steps fit inside the common active interval; otherwise do not label
    asynchronous per-request progress as a fixed-batch decode measurement.
    """
    if len(requests) != concurrency or min(len(r["token_seconds"]) for r in requests) < 16:
        return {"status": "INSUFFICIENT_SAMPLES"}
    absolute = [[r["start_seconds"] + t for t in r["token_seconds"]] for r in requests]
    last = min(len(t) for t in absolute) - 2
    begin = max(t[burn_in] for t in absolute)
    end = max(t[last] for t in absolute)
    if begin >= end or end >= min(t[-1] for t in absolute):
        return {"status": "NO_COMMON_DECODE_WINDOW"}
    step_ends = [max(t[i] for t in absolute) for i in range(burn_in, last + 1)]
    intervals = [b - a for a, b in zip(step_ends, step_ends[1:])]
    mean = statistics.mean(intervals)
    middle = len(intervals) // 2
    drift = abs(statistics.mean(intervals[:middle]) - statistics.mean(intervals[middle:])) / mean
    cv = statistics.pstdev(intervals) / mean
    stable = drift <= 0.20 and cv <= 0.30
    return {
        "status": "STABLE_SHORT_WINDOW" if stable else "VARIABLE_SHORT_WINDOW",
        "start_seconds": begin,
        "end_seconds": end,
        "duration_seconds": end - begin,
        "decode_steps": len(intervals),
        "output_tokens": len(intervals) * concurrency,
        "output_tokens_per_second": len(intervals) * concurrency / (end - begin),
        "step_seconds": intervals,
        "step_mean_seconds": mean,
        "step_cv": cv,
        "half_window_mean_relative_difference": drift,
        "criterion": "heuristic only: half-window mean difference <=20%, step CV <=30%",
    }


async def benchmark(url, prompts, output_tokens, concurrency, timeout_seconds, on_request=None):
    """Finite request set, at most C outstanding; refill if N exceeds C."""
    if not prompts or min(output_tokens, concurrency, timeout_seconds) <= 0:
        raise ValueError("Positive workload and timeout required")
    origin = time.perf_counter()
    completed = []
    pending = iter(enumerate(prompts))
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=None, limits=limits, trust_env=False) as client:

        async def worker():
            for request_id, prompt in pending:
                result = await request_tokens(
                    client, url, prompt, output_tokens, request_id, origin
                )
                completed.append(result)
                if on_request:
                    on_request(result)

        async with asyncio.timeout(timeout_seconds):
            async with asyncio.TaskGroup() as group:
                for _ in range(min(concurrency, len(prompts))):
                    group.create_task(worker())
    seconds = time.perf_counter() - origin
    completed.sort(key=lambda r: r["request_id"])
    output_count = sum(len(r["output_ids"]) for r in completed)
    input_count = sum(r["input_tokens"] for r in completed)
    return {
        "status": "COMPLETE_DIAGNOSTIC_ONLY",
        "concurrency": concurrency,
        "num_requests": len(prompts),
        "completed_requests": len(completed),
        "output_tokens_per_request": output_tokens,
        "elapsed_seconds": seconds,
        "request_throughput": len(completed) / seconds,
        "input_tokens_per_second": input_count / seconds,
        "output_tokens_per_second": output_count / seconds,
        "total_tokens_per_second": (input_count + output_count) / seconds,
        "latency": latency_summary([completed]),
        "steady_decode": steady_window(completed, concurrency),
        "requests": completed,
    }
