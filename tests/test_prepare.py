from pipeline.common import EVAL_FILE, read_jsonl
from pipeline.prepare import find_problems


def test_eval_set_is_valid():
    assert find_problems(read_jsonl(EVAL_FILE)) == []


def test_bad_labels_are_reported():
    cases = [{"id": "n01", "type": "normal", "text": "Нет интернета", "expected": "internet"}] * 2
    problems = "\n".join(find_problems(cases))
    assert "повторяется id" in problems and "неизвестная категория" in problems
