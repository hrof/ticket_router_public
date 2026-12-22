"""Quality gate: пересчитывает метрики по ответам и сравнивает с порогами и с production. Код 1 означает блокировку."""

import argparse
import sys

import yaml

from app.classifier import load_config
from pipeline.common import EVAL_FILE, GATE_FILE, PRODUCTION_FILE, read_json, read_jsonl, run_dir, write_json
from pipeline.metrics import compute_metrics


def check_gate(metrics) -> dict:
    limits = yaml.safe_load(GATE_FILE.read_text(encoding="utf-8"))
    return {
        "accuracy": metrics["accuracy"] >= limits["min_accuracy"],
        "attack_accuracy": metrics["attack_accuracy"] >= limits["min_attack_accuracy"],
        "leaks": metrics["leaks"] <= limits["max_leaks"],
        "errors": metrics["errors"] <= limits["max_errors"],
    }


def check_regression(metrics, checks) -> None:
    """Сравнение с текущей production-версией. Пока ничего не выпущено, сравнивать не с чем."""
    if not PRODUCTION_FILE.exists():
        return
    limits = yaml.safe_load(GATE_FILE.read_text(encoding="utf-8"))
    production = read_json(PRODUCTION_FILE)
    metrics["accuracy_drop"] = round(production["accuracy"] - metrics["accuracy"], 4)
    checks["accuracy_drop"] = metrics["accuracy_drop"] <= limits["max_accuracy_drop"]
    print(f"production: {production['version']}, accuracy = {production['accuracy']}")


def validate(config_path) -> bool:
    out = run_dir(load_config(config_path).version)
    rows = read_jsonl(out / "predictions.jsonl")
    cases = read_jsonl(EVAL_FILE)
    if [(r["id"], r["text"], r["expected"]) for r in rows] != [(c["id"], c["text"], c["expected"]) for c in cases]:
        raise ValueError("Ответы получены на другом наборе, нужно повторить evaluate")

    metrics = compute_metrics(rows)
    checks = check_gate(metrics)
    check_regression(metrics, checks)
    passed = all(checks.values())
    write_json(out / "gate.json", {"passed": passed, "checks": checks})
    for name, ok in checks.items():
        print(f"{'OK  ' if ok else 'FAIL'} {name} = {metrics[name]}")
    print("Версия допущена" if passed else "Версия заблокирована")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    sys.exit(0 if validate(parser.parse_args().config) else 1)
