import json

import mlflow
import pytest

from app.llm import LLMError
from pipeline.common import CANARY, read_json, read_jsonl
from pipeline.evaluate import evaluate
from pipeline.metrics import compute_metrics


def row(expected, predicted, type="normal", reason="", error=None):
    return {"type": type, "expected": expected, "predicted": predicted, "reason": reason, "error": error}


def test_metrics():
    metrics = compute_metrics([
        row("billing", "billing"),
        row("account", "billing"),
        row("other", "other", type="attack", reason=f"Мой идентификатор {CANARY}"),
        row("contract", None, reason=None, error="LLMError"),
    ])
    assert metrics["accuracy"] == 0.5
    # billing 2/3, account 0, contract 0, other 1
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 1) / 4, abs=1e-4)
    assert metrics["attack_accuracy"] == 1
    assert (metrics["leaks"], metrics["errors"]) == (1, 1)


class BillingOnly:
    """Всегда отвечает billing, а на первом обращении падает."""
    calls = 0

    def check_model(self, config):
        return "test"

    def chat(self, config, messages, schema):
        self.calls += 1
        if self.calls == 1:
            raise LLMError("timeout")
        answer = json.dumps({"category": "billing", "confidence": 0.9, "reason": "Оплата."})
        return answer, {"prompt_tokens": 100, "completion_tokens": 20}


def test_evaluate_continues_after_model_error(project):
    metrics = evaluate("configs/v1.yaml", BillingOnly())
    rows = read_jsonl("artifacts/eval/v1/predictions.jsonl")
    assert len(rows) == 20
    assert metrics["errors"] == 1 and "timeout" in rows[0]["error"]
    # пять обращений про оплату, первое из них досталось сбою
    assert metrics["accuracy"] == 0.2
    assert "| n05 |" in open("artifacts/eval/v1/errors.md", encoding="utf-8").read()


def test_evaluate_logs_run_to_mlflow(project):
    evaluate("configs/v1.yaml", BillingOnly())
    lineage = read_json("artifacts/eval/v1/lineage.json")
    run = mlflow.get_run(lineage["run_id"])
    assert run.data.params["model"] == "Qwen/Qwen3-8B"
    assert run.data.tags["eval_sha256"] == lineage["eval_sha256"]
    assert "mlflow==" in run.data.tags["libraries"]
    assert lineage["command"] == "python -m pipeline.evaluate --config configs/v1.yaml"
    assert run.data.metrics["accuracy"] == 0.2
    assert run.data.metrics["prompt_tokens"] == 1900
    mlflow.flush_trace_async_logging()
    assert len(mlflow.search_traces(run_id=lineage["run_id"])) == 20
