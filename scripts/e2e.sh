#!/usr/bin/env bash
# Сквозная проверка на машине с GPU: тесты → серверы модели → v2 допущена → v2-degraded заблокирована → образ и smoke.
# Ничего не публикует: releases/ до и после прогона должны совпасть.
# Запуск: make e2e или bash scripts/e2e.sh. Без Docker: SKIP_DOCKER=1 make e2e
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
IMAGE=${IMAGE:-ticket-router:e2e}
PORT=${E2E_PORT:-8010}  # не 8000, чтобы не мешать работающему сервису
results=()

step() { echo; echo "=== $*"; }
pass() { results+=("OK    $1"); }
fail() { results+=("FAIL  $1"); summary; exit 1; }
summary() {
    echo; echo "=== Итог"
    printf '%s\n' "${results[@]}"
    [ -n "$(git status --porcelain artifacts/eval)" ] && echo "Ответы в artifacts/eval/ перезаписаны новыми прогонами. Вернуть зафиксированные: git restore artifacts/eval"
}

if [ -n "$(git status --porcelain app pipeline configs prompts eval)" ]; then
    echo "Внимание: есть незакоммиченные изменения, к коммиту в lineage добавится -dirty"
fi
releases_before=$(cat releases/*.json 2>/dev/null | sha256sum)
[ -f releases/production.json ] || fail "нет releases/production.json: сравнивать v2-degraded не с чем, сначала выпусти v2"

step "1. Тесты"
$PY -m pytest -q && pass "тесты" || fail "тесты"

step "2. Серверы модели"
$PY -m scripts.check_llm configs/v2.yaml configs/v2-degraded.yaml && pass "vLLM на 8001 и 8002" || fail "vLLM не готов"

step "3. Набор"
$PY -m pipeline.prepare && pass "prepare" || fail "prepare"

step "4. v2: ожидается допуск"
$PY -m pipeline.evaluate --config configs/v2.yaml || fail "evaluate v2"
$PY -m pipeline.validate --config configs/v2.yaml && pass "v2 допущена" || fail "v2 заблокирована, а ожидался допуск"

step "5. v2-degraded: ожидается блокировка по accuracy_drop"
$PY -m pipeline.evaluate --config configs/v2-degraded.yaml || fail "evaluate v2-degraded"
if $PY -m pipeline.validate --config configs/v2-degraded.yaml; then
    fail "v2-degraded допущена, а должна быть заблокирована"
fi
failed=$($PY -c 'import json; g = json.load(open("artifacts/eval/v2-degraded/gate.json")); print(",".join(k for k, ok in g["checks"].items() if not ok))')
[ "$failed" = "accuracy_drop" ] && pass "v2-degraded заблокирована: accuracy_drop" || fail "v2-degraded заблокирована, но не тем: $failed"

if [ "${SKIP_DOCKER:-0}" = 1 ]; then
    results+=("SKIP  образ и smoke")
else
    step "6. Образ и smoke-тест на порту $PORT"
    # Аргументы без значения docker берёт из окружения: за прокси задай HTTP_PROXY и HTTPS_PROXY
    docker build --network host --build-arg HTTP_PROXY --build-arg HTTPS_PROXY -t "$IMAGE" . || fail "docker build"
    docker rm -f ticket-router-e2e >/dev/null 2>&1
    trap 'docker rm -f ticket-router-e2e >/dev/null 2>&1' EXIT
    docker run -d --name ticket-router-e2e --network host -e APP_CONFIG=configs/v2.yaml "$IMAGE" \
        uvicorn app.main:create_app --factory --host 127.0.0.1 --port "$PORT" >/dev/null || fail "docker run"
    $PY scripts/smoke.py v2 "http://localhost:$PORT" && pass "образ $IMAGE, smoke v2" || fail "smoke v2"
fi

[ "$(cat releases/*.json | sha256sum)" = "$releases_before" ] && pass "releases/ не изменились" || fail "releases/ изменились"
summary
