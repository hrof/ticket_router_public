import json

import httpx
import pytest

from app.classifier import build_messages, classify, load_config
from app.llm import LLMError, VLLMClient
from pipeline.common import EVAL_FILE, read_jsonl


def test_request_and_answer():
    def server(request):
        sent = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert sent["model"] == "Qwen/Qwen3-8B"
        assert sent["messages"][1]["content"] == "Списали дважды"
        schema = sent["response_format"]["json_schema"]["schema"]
        assert "tech_issue" in schema["properties"]["category"]["enum"]
        answer = '{"category": "billing", "confidence": 0.9, "reason": "Двойное списание."}'
        return httpx.Response(200, json={
            "choices": [{"message": {"content": answer}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140},
        })

    client = VLLMClient("http://vllm", transport=httpx.MockTransport(server))
    prediction, usage = classify(load_config("configs/v1.yaml"), client, "Списали дважды")
    assert prediction.category == "billing"
    assert usage == {"prompt_tokens": 120, "completion_tokens": 20}


def test_v2_prompt_wraps_ticket_and_has_no_eval_cases():
    system, user = build_messages(load_config("configs/v2.yaml"), "Нет интернета")
    assert user["content"] == "<ticket>Нет интернета</ticket>"
    assert not [c["id"] for c in read_jsonl(EVAL_FILE) if c["text"] in system["content"]]


def test_wrong_model_on_port():
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, json={"version": "0", "data": [{"id": "Qwen/Qwen3-0.6B"}]}))
    with pytest.raises(LLMError, match="а нужна Qwen/Qwen3-8B"):
        VLLMClient("http://vllm", transport=transport).check_model(load_config("configs/v1.yaml"))
