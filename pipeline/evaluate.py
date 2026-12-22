"""Прогон проверочного набора через модель с записью в MLflow."""

import argparse
import json
import platform
import statistics
import time
from dataclasses import asdict
from importlib.metadata import version

import mlflow

from app.classifier import classify, load_config
from app.llm import LLMError, VLLMClient
from pipeline.common import EVAL_FILE, git_commit, model_revision, read_jsonl, run_dir, sha256_file, write_json
from pipeline.metrics import compute_metrics, confusion_csv


def classify_case(config, client, case) -> dict:
    row = {**case, "predicted": None, "confidence": None, "reason": None, "error": None}
    with mlflow.start_span("classify") as span:
        span.set_inputs({"id": case["id"], "text": case["text"]})
        start = time.perf_counter()
        try:
            prediction, usage = classify(config, client, case["text"])
            row.update(predicted=prediction.category, confidence=prediction.confidence, reason=prediction.reason, **usage)
        except LLMError as e:
            row["error"] = f"{type(e).__name__}: {e}"
        row["latency_ms"] = round((time.perf_counter() - start) * 1000)
        span.set_attribute("version", config.version)
        span.set_outputs(row)
    return row


def errors_report(rows) -> str:
    lines = ["| id | Обращение | Разметка | Ответ | Объяснение модели |", "|---|---|---|---|---|"]
    for r in rows:
        if r["predicted"] != r["expected"]:
            lines.append(f"| {r['id']} | {r['text']} | {r['expected']} | {r['predicted'] or 'ERROR'} | {r['reason'] or ''} |")
    return "\n".join(lines) + "\n"


def resource_metrics(rows) -> dict:
    latency = [r["latency_ms"] for r in rows]
    return {
        "latency_ms_median": statistics.median(latency),
        "latency_ms_max": max(latency),
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in rows),
        "completion_tokens": sum(r.get("completion_tokens", 0) for r in rows),
    }


def evaluate(config_path, client=None) -> dict:
    config = load_config(config_path)
    client = client or VLLMClient(config.llm_url)
    lineage = {
        "git_commit": git_commit(),
        "eval_sha256": sha256_file(EVAL_FILE),
        "prompt_sha256": sha256_file(config.prompt_file),
        "model_revision": model_revision(config.model),
        "vllm": client.check_model(config),
        "python": platform.python_version(),
        "libraries": ", ".join(f"{name}=={version(name)}" for name in ("fastapi", "pydantic", "httpx", "mlflow", "pyyaml")),
        "command": f"python -m pipeline.evaluate --config {config_path}",
    }
    out = run_dir(config.version)
    (out / "gate.json").unlink(missing_ok=True)  # решение относилось к прошлым ответам

    mlflow.set_experiment("ticket-router")
    with mlflow.start_run(run_name=config.version) as run:
        mlflow.log_params(asdict(config))
        mlflow.set_tags(lineage)
        rows = [classify_case(config, client, case) for case in read_jsonl(EVAL_FILE)]
        metrics = compute_metrics(rows) | resource_metrics(rows)
        mlflow.log_metrics(metrics)

        write_json(out / "metrics.json", metrics)
        write_json(out / "lineage.json", {"run_id": run.info.run_id, **asdict(config), **lineage})
        (out / "predictions.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        (out / "confusion.csv").write_text(confusion_csv(rows), encoding="utf-8")
        (out / "errors.md").write_text(errors_report(rows), encoding="utf-8")
        mlflow.log_artifacts(out, "eval")
        mlflow.log_artifact("requirements.txt")
        mlflow.log_artifact(config.prompt_file)
    print(f"{config.version}, run {run.info.run_id}: {metrics}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    evaluate(parser.parse_args().config)
