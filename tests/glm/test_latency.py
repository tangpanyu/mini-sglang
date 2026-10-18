import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from glm_latency import TokenTrace, distribution, latency_summary  # noqa: E402


def reply(*rows):
    return SimpleNamespace(data=[SimpleNamespace(uid=uid, finished=end) for uid, end in rows])


def test_staggered_delivery_and_shared_batch_timestamp():
    clock = iter([100.0, 101.0, 103.0, 106.0, 110.0])
    trace = TokenTrace(2, lambda: next(clock))
    trace.receive(reply((0, False)))
    trace.receive(reply((0, False), (1, False)))
    trace.receive(reply((0, True), (1, False)))
    trace.receive(reply((1, True)))
    requests = trace.requests(3)
    assert requests[0]["token_seconds"] == [1, 3, 6]
    assert requests[1]["token_seconds"] == [3, 6, 10]
    summary = latency_summary([requests])
    assert summary["ttft_seconds"]["p50"] == 2
    assert summary["e2e_seconds"]["p95"] == 9.8
    assert summary["tpot_seconds"]["mean"] == 3
    assert summary["itl_seconds"]["count"] == 4
    assert summary["itl_seconds"]["mean"] == 3


def test_single_token_and_incomplete_trace():
    clock = iter([0.0, 2.0, 3.0])
    trace = TokenTrace(1, lambda: next(clock))
    with pytest.raises(ValueError, match="Incomplete"):
        trace.requests(1)
    trace.receive(reply((0, True)))
    summary = latency_summary([trace.requests(1)])
    assert summary["ttft_seconds"]["p99"] == 2
    assert summary["tpot_seconds"]["mean"] is None
    assert summary["itl_seconds"]["count"] == 0
    with pytest.raises(ValueError, match="after request finished"):
        trace.receive(reply((0, True)))
    assert distribution([])["p50"] is None
