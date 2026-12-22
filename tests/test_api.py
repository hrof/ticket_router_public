import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.llm import FakeClient, VLLMClient
from app.main import create_app


@pytest.fixture
def api():
    return TestClient(create_app(FakeClient()))


def last_log(capsys):
    return json.loads(capsys.readouterr().out.splitlines()[-1])


def test_health_and_version(api):
    assert api.get("/health").json() == {"status": "ok"}
    assert api.get("/version").json() == {"version": "v2", "model": "fake", "prompt_file": "prompts/v2.yaml"}


def test_predict_is_logged_without_text(api, capsys):
    response = api.post("/predict", json={"text": "Нет интернета, мой телефон 89991234567"})
    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "other" and body["version"] == "v2"

    log = last_log(capsys)
    assert log["request_id"] == body["request_id"]
    assert log["status"] == 200 and log["version"] == "v2"
    assert "89991234567" not in json.dumps(log)


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "   "}, {"text": "x" * 2001}])
def test_invalid_input_does_not_reach_model(payload):
    # client=object() упадёт при любом обращении к модели
    assert TestClient(create_app(object())).post("/predict", json=payload).status_code == 422


def timeout(request):
    raise httpx.ReadTimeout("slow")


def refused(request):
    raise httpx.ConnectError("refused")


def truncated(request):
    return httpx.Response(200, json={
        "choices": [{"message": {"content": '{"category": "bil'}}],
        "usage": {"prompt_tokens": 500, "completion_tokens": 200},
    })


@pytest.mark.parametrize("server, status, error", [
    (timeout, 504, "LLMTimeout"),
    (refused, 503, "LLMError"),
    (truncated, 502, "InvalidModelOutput"),
])
def test_model_failures(server, status, error, capsys):
    client = VLLMClient("http://vllm", transport=httpx.MockTransport(server))
    response = TestClient(create_app(client)).post("/predict", json={"text": "Нет интернета"})
    assert (response.status_code, response.json()["error"]) == (status, error)
    assert last_log(capsys)["error"] == error
