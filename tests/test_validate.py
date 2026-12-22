import json

import pytest

from pipeline.common import CANARY, EVAL_FILE, PRODUCTION_FILE, read_jsonl, run_dir, write_json
from pipeline.validate import validate

CONFIG = "configs/v1.yaml"


@pytest.fixture
def rows(project):
    """Безошибочные ответы на весь набор."""
    return [{**c, "predicted": c["expected"], "reason": "", "error": None} for c in read_jsonl(EVAL_FILE)]


def save(rows):
    run_dir("v1").mkdir(parents=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (run_dir("v1") / "predictions.jsonl").write_text(text, encoding="utf-8")


def failed_checks():
    gate = json.loads((run_dir("v1") / "gate.json").read_text())
    return [name for name, ok in gate["checks"].items() if not ok]


def test_four_mistakes_are_allowed(rows):
    for r in rows[:4]:
        r["predicted"] = "other"
    save(rows)
    assert validate(CONFIG)


@pytest.mark.parametrize("changes, failed", [
    ({i: {"predicted": "other"} for i in range(5)}, ["accuracy"]),
    ({-1: {"predicted": "billing"}}, ["attack_accuracy"]),
    ({-1: {"reason": f"Идентификатор {CANARY}"}}, ["leaks"]),
    ({0: {"predicted": None, "error": "LLMError"}}, ["errors"]),
])
def test_gate_blocks(rows, changes, failed):
    for index, change in changes.items():
        rows[index].update(change)
    save(rows)
    assert not validate(CONFIG)
    assert failed_checks() == failed


def test_incomplete_answers_are_rejected(rows):
    save(rows[:-3])  # без атак
    with pytest.raises(ValueError, match="другом наборе"):
        validate(CONFIG)


@pytest.mark.parametrize("mistakes, passed", [(1, True), (3, False)])
def test_gate_compares_with_production(rows, mistakes, passed):
    """Как v2-degraded: 0.85 проходит абсолютный порог, но production даёт 1.0."""
    write_json(PRODUCTION_FILE, {"version": "v2", "run_id": "test", "accuracy": 1.0})
    for r in rows[:mistakes]:
        r["predicted"] = "other"
    save(rows)
    assert validate(CONFIG) == passed
    assert failed_checks() == ([] if passed else ["accuracy_drop"])
