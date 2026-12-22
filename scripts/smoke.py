"""Проверка запущенного сервиса: python scripts/smoke.py v2 [адрес]."""

import sys

import httpx

version = sys.argv[1]
url = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8000"

# retries нужны, если сервис ещё запускается
with httpx.Client(base_url=url, timeout=60, transport=httpx.HTTPTransport(retries=5)) as api:
    assert api.get("/health").status_code == 200
    running = api.get("/version").json()["version"]
    assert running == version, f"запущена {running}, а ожидалась {version}"
    answer = api.post("/predict", json={"text": "Списали абонентскую плату два раза"})
    assert answer.status_code == 200, answer.text
    assert api.post("/predict", json={"text": " "}).status_code == 422

print(f"{version} работает, ответ на проверочный запрос: {answer.json()['category']}")
