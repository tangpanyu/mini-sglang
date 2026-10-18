import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import torch
from fastapi.testclient import TestClient
from minisgl.core import SamplingParams
from minisgl.message import TokenizeMsg, UserReply
from minisgl.server import api_server
from minisgl.tokenizer.tokenize import TokenizeManager

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from glm_serving_bench import request_tokens, steady_window  # noqa: E402


def test_exact_input_ids_stream_counts_empty_tokens_and_releases_frontend(monkeypatch):
    config = SimpleNamespace(model_config=SimpleNamespace(vocab_size=100), max_seq_len=16)
    state = api_server.FrontendManager(config, None, None)
    messages = []

    async def send(msg):
        messages.append(msg)
        state.ack_map[msg.uid] = [
            UserReply(msg.uid, "", False, 10),
            UserReply(msg.uid, "中", True, 11),
        ]
        state.event_map[msg.uid].set()

    state.send_one = send
    monkeypatch.setattr(api_server, "_GLOBAL_STATE", state)
    client = TestClient(api_server.app)
    payload = {
        "input_ids": [3, 5, 7],
        "sampling_params": {"max_new_tokens": 2, "ignore_eos": True},
        "stream": True,
    }
    response = client.post("/generate", json=payload)
    assert response.status_code == 200
    data = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert data[-1] == "[DONE]"
    assert [json.loads(line)["token_id"] for line in data[:-1]] == [10, 11]
    assert [json.loads(line)["meta_info"]["completion_tokens"] for line in data[:-1]] == [1, 2]
    assert not state.ack_map and not state.event_map
    restored = TokenizeMsg.decoder(TokenizeMsg.encoder(messages[0]))
    ids = TokenizeManager(None).tokenize([restored])[0]
    assert ids.dtype == torch.int32 and ids.tolist() == [3, 5, 7]
    assert restored.sampling_params == SamplingParams(max_tokens=2, ignore_eos=True)
    for bad_ids in ([], [-1], [100], [True], [1] * 16):
        assert client.post("/generate", json=payload | {"input_ids": bad_ids}).status_code == 422
    assert len(messages) == 1
    # Legacy text requests still use the original raw-text stream.
    legacy = client.post("/generate", json={"prompt": "hi", "max_tokens": 2})
    assert legacy.status_code == 200 and "data: 中" in legacy.text
    assert messages[-1].input_ids is None and messages[-1].text == "hi"


class FragmentedStream(httpx.AsyncByteStream):
    def __init__(self, data):
        self.data = data

    async def __aiter__(self):
        for index in range(0, len(self.data), 7):
            yield self.data[index : index + 7]


@pytest.mark.parametrize("bad_count,missing_end", [(False, False), (True, False), (False, True)])
def test_stream_reader_handles_fragmentation_and_rejects_incomplete_tokens(bad_count, missing_end):
    events = [
        {"text": "", "token_id": 5, "meta_info": {"completion_tokens": 1, "finished": False}},
        {
            "text": "中",
            "token_id": 6,
            "meta_info": {"completion_tokens": 3 if bad_count else 2, "finished": True},
        },
    ]
    data = "".join("data: " + json.dumps(e, ensure_ascii=False) + "\n\n" for e in events)
    if not missing_end:
        data += "data: [DONE]\n\n"

    async def run():
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, stream=FragmentedStream(data.encode()))
        )
        async with httpx.AsyncClient(transport=transport) as client:
            return await request_tokens(client, "http://localhost", [3], 2, 0, time.perf_counter())

    if bad_count or missing_end:
        with pytest.raises(ValueError):
            asyncio.run(run())
    else:
        result = asyncio.run(run())
        assert result["output_ids"] == [5, 6] and len(result["token_seconds"]) == 2
        assert result["e2e_seconds"] >= result["ttft_seconds"] >= 0


def test_common_window_excludes_prefill_tail_and_detects_drift():
    rows = [
        {"start_seconds": 0, "token_seconds": [10 + i * 0.1 for i in range(32)]} for _ in range(4)
    ]
    result = steady_window(rows, 4)
    assert result["status"] == "STABLE_SHORT_WINDOW"
    assert result["output_tokens_per_second"] == pytest.approx(40)
    assert result["decode_steps"] == 26
    assert result["start_seconds"] == 10.4 and result["end_seconds"] == 13.0
    drifting = [
        {"start_seconds": 0, "token_seconds": [10 + 0.01 * i * i for i in range(32)]}
        for _ in range(4)
    ]
    assert steady_window(drifting, 4)["status"] == "VARIABLE_SHORT_WINDOW"
    assert steady_window(rows, 3)["status"] == "INSUFFICIENT_SAMPLES"
