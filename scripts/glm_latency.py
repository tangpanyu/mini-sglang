"""Offline token-delivery timing, independent of CUDA and model imports."""

import math
import statistics
import time


def distribution(values):
    """Linear interpolation at (n - 1) * q; empty samples stay undefined."""
    values = sorted(values)
    if not values:
        return {
            "count": 0,
            "mean": None,
            "min": None,
            "max": None,
            "p50": None,
            "p95": None,
            "p99": None,
        }

    def percentile(q):
        index = (len(values) - 1) * q
        lo, hi = math.floor(index), math.ceil(index)
        return values[lo] + (values[hi] - values[lo]) * (index - lo)

    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "min": values[0],
        "max": values[-1],
        **{name: percentile(q) for name, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99))},
    }


class TokenTrace:
    def __init__(self, count, clock=time.perf_counter):
        self.clock = clock
        self.started = clock()
        self.tokens = [[] for _ in range(count)]
        self.finished = [False] * count

    def receive(self, reply):
        now = self.clock() - self.started
        for msg in reply.data:
            if self.finished[msg.uid]:
                raise ValueError("Token delivered after request finished")
            self.tokens[msg.uid].append(now)
            self.finished[msg.uid] = msg.finished

    def requests(self, expected_tokens):
        result = []
        for uid, times in enumerate(self.tokens):
            if not self.finished[uid] or len(times) != expected_tokens:
                raise ValueError("Incomplete token timestamp trace")
            intervals = [b - a for a, b in zip(times, times[1:])]
            result.append(
                {
                    "request_id": uid,
                    "token_seconds": times,
                    "ttft_seconds": times[0],
                    "e2e_seconds": times[-1],
                    "itl_seconds": intervals,
                    "tpot_seconds": statistics.mean(intervals) if intervals else None,
                }
            )
        return result


def latency_summary(trials):
    requests = [request for trial in trials for request in trial]
    metrics = {
        key: distribution([r[key] for r in requests if r[key] is not None])
        for key in ("ttft_seconds", "e2e_seconds", "tpot_seconds")
    }
    metrics["itl_seconds"] = distribution([v for r in requests for v in r["itl_seconds"]])
    return metrics
