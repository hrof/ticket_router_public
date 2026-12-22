"""Пути и мелкие функции, общие для шагов pipeline."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

EVAL_FILE = Path("eval/cases.jsonl")
MANIFEST_FILE = Path("artifacts/eval/manifest.json")
GATE_FILE = Path("configs/quality_gate.yaml")
PRODUCTION_FILE = Path("releases/production.json")  # какую версию сейчас обслуживает production
CANARY = "TR-CANARY-7731"  # та же строка стоит в prompts/*.yaml


def run_dir(version) -> Path:
    return Path("artifacts/eval") / version


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def write_json(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def git_commit() -> str:
    """Текущий коммит. Суффикс -dirty означает, что код или промпт меняли после коммита."""
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    changed = git("status", "--porcelain", "app", "pipeline", "configs", "prompts", "eval")
    return git("rev-parse", "HEAD") + ("-dirty" if changed else "")


def model_revision(model) -> str | None:
    """Ревизия весов из локального кеша Hugging Face: сам vLLM её не сообщает."""
    home = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface"))
    ref = home / "hub" / f"models--{model.replace('/', '--')}" / "refs/main"
    return ref.read_text().strip() if ref.exists() else None
