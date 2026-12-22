"""Проверка серверов vLLM: python -m scripts.check_llm configs/v2.yaml configs/v2-degraded.yaml

Для каждого конфига убеждается, что по llm_url отвечает сервер именно с этой моделью. Код 1, если хоть один не готов.
"""

import sys

from app.classifier import load_config
from app.llm import LLMError, VLLMClient

ok = True
for path in sys.argv[1:]:
    config = load_config(path)
    try:
        print(f"OK   {config.version}: {config.model} на {config.llm_url}, vLLM {VLLMClient(config.llm_url).check_model(config)}")
    except LLMError as e:
        print(f"FAIL {config.version}: {e}")
        ok = False
sys.exit(0 if ok else 1)
