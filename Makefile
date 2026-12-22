# Короткие команды для повторяющихся шагов. Версия выбирается через V: make eval V=v3
# Каждая цель это одна-две обычные команды из README, их можно запускать и руками.
PY = .venv/bin/python
V ?= v2
CONFIG = configs/$(V).yaml
IMAGE ?= ticket-router:1.1

test:
	$(PY) -m pytest -q

check-llm:  # отвечают ли серверы vLLM нужными моделями
	$(PY) -m scripts.check_llm configs/v2.yaml configs/v2-degraded.yaml

eval:
	$(PY) -m pipeline.prepare
	$(PY) -m pipeline.evaluate --config $(CONFIG)

validate:
	$(PY) -m pipeline.validate --config $(CONFIG)

gate: eval validate  # оценка и quality gate одной командой: make gate V=v3

publish:
	$(PY) -m pipeline.publish --config $(CONFIG)

# За прокси перед сборкой: export HTTP_PROXY=... HTTPS_PROXY=... (docker возьмёт их из окружения)
docker-build:
	docker build --network host --build-arg HTTP_PROXY --build-arg HTTPS_PROXY -t $(IMAGE) .

docker-run:  # заменить работающий контейнер версией V
	-docker rm -f ticket-router
	docker run -d --name ticket-router --network host -e APP_CONFIG=$(CONFIG) $(IMAGE)

smoke:
	$(PY) scripts/smoke.py $(V)

monitor:
	docker logs ticket-router 2>&1 | $(PY) scripts/monitor.py

e2e:  # всё подряд на машине с GPU, ничего не публикует
	bash scripts/e2e.sh

.PHONY: test check-llm eval validate gate publish docker-build docker-run smoke monitor e2e
