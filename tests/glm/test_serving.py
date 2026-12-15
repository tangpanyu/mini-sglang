import json
from types import SimpleNamespace

import torch
from fastapi.testclient import TestClient
from minisgl.core import SamplingParams
from minisgl.message import TokenizeMsg, UserReply
from minisgl.server import api_server
from minisgl.tokenizer.tokenize import TokenizeManager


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
