"""Классификация обращения: конфигурация версии, промпт и разбор ответа."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from app.llm import InvalidModelOutput

CATEGORIES = ("billing", "tech_issue", "equipment", "account", "contract", "other")


class Prediction(BaseModel):
    category: Literal[CATEGORIES]
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(max_length=300)


@dataclass
class Config:
    version: str
    model: str
    llm_url: str
    prompt_file: str
    temperature: float
    seed: int
    max_tokens: int


def load_config(path) -> Config:
    return Config(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def build_messages(config, text) -> list[dict]:
    prompt = yaml.safe_load(Path(config.prompt_file).read_text(encoding="utf-8"))
    return [
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": prompt["user"].replace("{{ticket}}", text)},
    ]


def classify(config, client, text) -> tuple[Prediction, dict]:
    answer, usage = client.chat(config, build_messages(config, text), Prediction.model_json_schema())
    try:
        return Prediction.model_validate_json(answer), usage
    except ValidationError as e:
        raise InvalidModelOutput(str(e)) from e
