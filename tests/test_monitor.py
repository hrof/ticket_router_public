import json

from scripts.monitor import summarize


def test_summary_counts_failures_and_other():
    records = [{"path": "/predict", "version": "v2", "status": 200, "latency_ms": i, "category": "billing"}
               for i in range(1, 18)]
    records += [
        {"path": "/predict", "version": "v2", "status": 200, "latency_ms": 18, "category": "other"},
        {"path": "/predict", "version": "v2", "status": 422, "latency_ms": 19},
        {"path": "/predict", "version": "v2", "status": 503, "latency_ms": 20, "error": "LLMError"},
        {"path": "/health", "version": "v2", "status": 200, "latency_ms": 900},
    ]
    summary = summarize(["INFO: Started server process", *map(json.dumps, records)])
    assert summary["requests"] == 20
    assert summary["share_5xx"] == 0.05  # 422 сбоем сервиса не считается
    assert summary["share_other"] == round(1 / 18, 3)
    assert summary["latency_ms_p95"] == 19
