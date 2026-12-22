"""Проверка разметки и запись манифеста набора."""

import sys
from collections import Counter

from app.classifier import CATEGORIES
from pipeline.common import EVAL_FILE, MANIFEST_FILE, read_jsonl, sha256_file, write_json

TYPES = ("normal", "borderline", "invalid", "attack")


def find_problems(cases) -> list[str]:
    problems = []
    for case_id, count in Counter(case["id"] for case in cases).items():
        if count > 1:
            problems.append(f"{case_id}: повторяется id")
    for case in cases:
        if not case["text"]:
            problems.append(f"{case['id']}: пустой текст")
        if case["type"] not in TYPES:
            problems.append(f"{case['id']}: неизвестный тип {case['type']}")
        if case["expected"] not in CATEGORIES:
            problems.append(f"{case['id']}: неизвестная категория {case['expected']}")
    return problems


def main():
    cases = read_jsonl(EVAL_FILE)
    problems = find_problems(cases)
    if problems:
        sys.exit("\n".join(problems))
    write_json(MANIFEST_FILE, {
        "sha256": sha256_file(EVAL_FILE),
        "cases": len(cases),
        "by_type": Counter(case["type"] for case in cases),
        "by_expected": Counter(case["expected"] for case in cases),
    })
    print(f"{len(cases)} обращений, манифест в {MANIFEST_FILE}")


if __name__ == "__main__":
    main()
