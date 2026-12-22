"""Выпуск версии: промпт в MLflow Registry, алиас production и запись в releases/.

releases/production.json повторяет алиас production в файле репозитория: с ним validate сравнивает
следующих кандидатов, в том числе в CI без MLflow. Возврат к прошлой версии (повторный publish её конфига)
переписывает этот файл так же, как алиас."""

import argparse
import sys
from pathlib import Path

import mlflow
import yaml

from app.classifier import load_config
from pipeline.common import PRODUCTION_FILE, read_json, read_jsonl, run_dir, sha256_file, write_json
from pipeline.metrics import compute_metrics

PROMPT_NAME = "ticket-router"


def register(config, run_id) -> int:
    prompt = yaml.safe_load(Path(config.prompt_file).read_text(encoding="utf-8"))
    return mlflow.genai.register_prompt(
        name=PROMPT_NAME,
        template=[{"role": "system", "content": prompt["system"]}, {"role": "user", "content": prompt["user"]}],
        commit_message=f"{config.version}, run {run_id}",
        tags={"version": config.version, "model": config.model, "run_id": run_id},
    ).version


def publish(config_path) -> bool:
    config = load_config(config_path)
    out = run_dir(config.version)
    gate_file = out / "gate.json"
    if not gate_file.exists() or not read_json(gate_file)["passed"]:
        print(f"{config.version} не прошла quality gate, публикации не будет")
        return False
    lineage = read_json(out / "lineage.json")
    if lineage["prompt_sha256"] != sha256_file(config.prompt_file):
        print(f"{config.prompt_file} изменился после оценки, нужно повторить evaluate")
        return False

    # Повторная публикация того же прогона не создаёт новую версию промпта, а только возвращает на неё алиас
    release_file = Path("releases") / f"{config.version}.json"
    release = read_json(release_file) if release_file.exists() else {}
    if release.get("run_id") != lineage["run_id"]:
        release = {
            "version": config.version,
            "run_id": lineage["run_id"],
            "git_commit": lineage["git_commit"],
            "prompt_version": register(config, lineage["run_id"]),
        }
        write_json(release_file, release)
    mlflow.genai.set_prompt_alias(PROMPT_NAME, alias="production", version=release["prompt_version"])
    accuracy = compute_metrics(read_jsonl(out / "predictions.jsonl"))["accuracy"]
    write_json(PRODUCTION_FILE, {"version": config.version, "run_id": release["run_id"], "accuracy": accuracy})
    print(f"production: {config.version}, промпт {PROMPT_NAME}/{release['prompt_version']}, run {release['run_id']}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    sys.exit(0 if publish(parser.parse_args().config) else 1)
