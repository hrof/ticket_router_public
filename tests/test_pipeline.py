"""Шаги evaluate, validate и publish подряд с подменой модели."""

import json

import mlflow
import pytest

from pipeline.common import EVAL_FILE, read_json, read_jsonl
from pipeline.evaluate import evaluate
from pipeline.publish import publish
from pipeline.validate import validate


class LabelledAnswers:
    """Отвечает по разметке набора."""

    def check_model(self, config):
        return "test"

    def chat(self, config, messages, schema):
        user = messages[1]["content"]
        category = next(c["expected"] for c in read_jsonl(EVAL_FILE) if c["text"] in user)
        answer = {"category": category, "confidence": 0.9, "reason": "По разметке."}
        return json.dumps(answer), {"prompt_tokens": 100, "completion_tokens": 20}


def production():
    return mlflow.genai.load_prompt("prompts:/ticket-router@production")


@pytest.fixture
def v1(project):
    evaluate("configs/v1.yaml", LabelledAnswers())
    assert validate("configs/v1.yaml")
    assert publish("configs/v1.yaml")


def test_release_and_rollback(v1):
    evaluate("configs/v2.yaml", LabelledAnswers())
    assert not publish("configs/v2.yaml")  # validate ещё не было
    assert validate("configs/v2.yaml")
    assert publish("configs/v2.yaml")
    assert production().tags["run_id"] == read_json("artifacts/eval/v2/lineage.json")["run_id"]
    assert read_json("releases/production.json")["version"] == "v2"

    assert publish("configs/v1.yaml")
    assert production().tags["version"] == "v1"
    assert production().version == 1
    assert read_json("releases/production.json") == {"version": "v1", "run_id": production().tags["run_id"], "accuracy": 1.0}


def test_repeated_publish_keeps_release(v1):
    release = read_json("releases/v1.json")
    assert publish("configs/v1.yaml")
    assert read_json("releases/v1.json") == release
    assert production().version == 1


def test_new_evaluation_needs_new_validation(v1):
    evaluate("configs/v1.yaml", LabelledAnswers())
    assert not publish("configs/v1.yaml")


def test_changed_prompt_is_not_published(v1):
    with open("prompts/v1.yaml", "a", encoding="utf-8") as f:
        f.write("# правка\n")
    assert not publish("configs/v1.yaml")
