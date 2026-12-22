"""Сводка по логу сервиса: docker logs ticket-router 2>&1 | python scripts/monitor.py"""

import json
import math
import statistics
import sys
from collections import Counter


def summarize(lines) -> dict:
    records = [json.loads(line) for line in lines if line.startswith("{")]
    predicts = [r for r in records if r["path"] == "/predict"]
    latency = sorted(r["latency_ms"] for r in predicts)
    categories = Counter(r["category"] for r in predicts if r["status"] == 200)
    return {
        "requests": len(predicts),
        "versions": Counter(r["version"] for r in predicts),
        "statuses": Counter(r["status"] for r in predicts),
        "share_5xx": round(sum(r["status"] >= 500 for r in predicts) / len(predicts), 3),
        "latency_ms_median": statistics.median(latency),
        "latency_ms_p95": latency[math.ceil(0.95 * len(latency)) - 1],
        "categories": categories,
        "share_other": round(categories["other"] / max(categories.total(), 1), 3),
    }


if __name__ == "__main__":
    print(json.dumps(summarize(sys.stdin), ensure_ascii=False, indent=2))
