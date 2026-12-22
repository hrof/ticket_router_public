"""Проверка одного обращения из терминала: python -m app 'текст'."""

import argparse

from app.classifier import classify, load_config
from app.llm import VLLMClient

parser = argparse.ArgumentParser()
parser.add_argument("text")
parser.add_argument("--config", default="configs/v1.yaml")
args = parser.parse_args()

config = load_config(args.config)
prediction, _ = classify(config, VLLMClient(config.llm_url), args.text)
print(prediction.model_dump_json(indent=2))
