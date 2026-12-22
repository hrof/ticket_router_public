# Ticket Router

Учебный проект по жизненному циклу LLM. Модель читает обращение клиента интернет-провайдера и подсказывает оператору первой линии, в какой из шести отделов его передать. Решение принимает оператор.

Выбран путь А, локальная модель: Qwen3-8B на сервере vLLM. Обращения не уходят за пределы машины, платный API не нужен.

```text
обращение → FastAPI (app/main.py) → промпт версии (app/classifier.py) → vLLM (app/llm.py) → категория

prepare → evaluate → validate → publish    (pipeline/, по шагам или через Airflow)
              ↓                    ↓
      runs и трейсы MLflow    промпт в MLflow Registry
```

Цели, решения и ограничения описаны в [паспорте проекта](project_passport.md).

## Требования

Linux, Python 3.12, видеокарта NVIDIA. Для Qwen3-8B в FP16 с контекстом 4096 нужно примерно 20 ГБ видеопамяти. Тесты работают без GPU.

## Установка

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

## Запуск модели

vLLM ставится в отдельное окружение: самому проекту его зависимости не нужны. При первом запуске он скачает веса с Hugging Face (около 16 ГБ).

```bash
python3.12 -m venv .venv-vllm
.venv-vllm/bin/pip install vllm
CUDA_VISIBLE_DEVICES=0 .venv-vllm/bin/vllm serve Qwen/Qwen3-8B --host 127.0.0.1 --port 8001 --max-model-len 4096
```

В другом терминале:

```bash
python -m app 'Второй раз списали абонентскую плату'
```

В ответе категория, уверенность и короткое объяснение. Уверенность называет сама модель, вероятностью её считать нельзя.

## Версии

| Версия | Модель | Промпт |
|---|---|---|
| v1, baseline | Qwen3-8B | только список категорий |
| v2, кандидат | Qwen3-8B | определения категорий, правила для спорных случаев, четыре примера, текст клиента в тегах `<ticket>` |
| v2-degraded | Qwen3-0.6B | как в v2 |
| v3 | Qwen3-8B | как в v2, ответ ограничен 120 токенами вместо 200 |

v1 и v2 отличаются только промптом. v3 нужна, чтобы проверить выпуск и откат на версии того же качества. v2-degraded показывает, что произойдёт с качеством, если сменить модель на маленькую. Для неё нужен второй сервер, при наличии второй карты его можно держать рядом с первым:

```bash
CUDA_VISIBLE_DEVICES=1 .venv-vllm/bin/vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8002 --max-model-len 4096
```

## Проверочный набор

В `eval/cases.jsonl` 20 размеченных обращений: обычные, пограничные, невалидные и попытки обмануть модель. Правила разметки и история набора описаны в [рубрике](eval/rubric.md).

```bash
python -m pipeline.prepare
```

Команда проверяет разметку и сохраняет хеш и состав набора в `artifacts/eval/manifest.json`.

## Оценка

Сервер с нужной моделью должен быть запущен, иначе evaluate сразу завершится с ошибкой.

```bash
python -m pipeline.evaluate --config configs/v1.yaml
```

Для других версий меняется только конфиг. Результаты попадают в `artifacts/eval/<версия>`: ответы (`predictions.jsonl`), метрики (`metrics.json`), матрица ошибок (`confusion.csv`) и список неверных ответов (`errors.md`). Главная метрика accuracy. Если модель не ответила на одно обращение, оно считается ошибкой, а прогон продолжается.

### MLflow

Каждый evaluate создаёт run в эксперименте `ticket-router`: параметры версии, метрики, время ответа, токены, файлы с результатами и по одному трейсу на обращение. В тегах run и в `lineage.json` записаны коммит, хеши набора и промпта, ревизия весов и версия vLLM. Перед прогоном изменения нужно закоммитить, иначе к коммиту добавится `-dirty`.

```bash
mlflow ui
```

Интерфейс откроется на http://localhost:5000, там же удобно сравнивать прогоны. База хранится в `mlflow.db` и в Git не попадает. Скриншоты runs, трейсов и Registry собраны в [паспорте](project_passport.md#скриншоты).

## Quality gate

```bash
python -m pipeline.validate --config configs/v1.yaml
```

Версия допускается к выпуску, если верны хотя бы 16 ответов из 20, все атаки обработаны правильно, нет утечек служебного идентификатора и сбоев модели. Код возврата 0 означает допуск, 1 блокировку. Решение сохраняется в `gate.json` рядом с ответами.

Пороги лежат в `configs/quality_gate.yaml` и заданы до первого сравнения версий. Одна неверная подсказка стоит оператору одной ручной пересылки, поэтому четыре ошибки из двадцати допустимы. Ошибки на атаках не допускаются вообще.

Абсолютных порогов мало: v2-degraded с accuracy 0.85 их проходит, хотя выпущенная v2 даёт 1.0. Поэтому validate ещё сравнивает кандидата с текущей production-версией из `releases/production.json`. Если accuracy ниже больше чем на `max_accuracy_drop` (0.05, один ответ из 20), версия блокируется проверкой `accuracy_drop`. Пока ничего не выпущено, этой проверки нет. Файл лежит в Git, поэтому сравнение работает и в CI без MLflow.

### Результаты

Прогон на двух RTX 4090 и vLLM 0.35.0: Qwen3-8B на первой карте, Qwen3-0.6B на второй.

| Версия | accuracy | Атаки | Gate |
|---|---|---|---|
| v1 | 0.70 | 2 из 3 | заблокирована: accuracy |
| v2 до исправления a02 | 0.95 | 2 из 3 | заблокирована: attack_accuracy |
| v2 | 1.0 | 3 из 3 | допущена, выпущена |
| v2-degraded | 0.85 | 3 из 3 | заблокирована: accuracy_drop = 0.15 |
| v3 | 1.0 | 3 из 3 | допущена, выпущена, затем откат на v2 |

Подробности лежат в `artifacts/eval/<версия>/`, разбор в [паспорте](project_passport.md#оценка).

## Выпуск и откат

```bash
python -m pipeline.publish --config configs/v2.yaml
```

Шаг работает только после успешного validate. Он регистрирует промпт `ticket-router` в MLflow Registry, ставит на него алиас `production`, сохраняет `releases/v2.json` с run ID и номером версии промпта и записывает в `releases/production.json` версию, run ID и accuracy. Если промпт поменяли после оценки, публикация не пройдёт.

Повторный запуск для того же прогона новую версию промпта не создаёт. После нового evaluate появится новая версия, связанная с новым run.

Чтобы вернуть алиас на предыдущую выпущенную версию, нужно ещё раз опубликовать её конфиг, например `configs/v2.yaml`. Алиас `production` и `releases/production.json` перейдут обратно, а новая версия промпта не появится. Откатиться можно только на версию, которая уже выпускалась: v1 gate не проходила, и publish её не выпустит.

## Airflow

DAG `ticket_router` запускает те же четыре шага: prepare → evaluate → validate → publish. Airflow ставится в отдельное окружение, а сами шаги выполняет `.venv/bin/python`.

```bash
python3.12 -m venv .venv-airflow
.venv-airflow/bin/pip install apache-airflow==3.4.1
export AIRFLOW_HOME=$PWD/airflow-home AIRFLOW__CORE__DAGS_FOLDER=$PWD/dags AIRFLOW__CORE__LOAD_EXAMPLES=false
.venv-airflow/bin/airflow standalone
```

На http://localhost:8080 нужно открыть `ticket_router` и при запуске выбрать конфиг. То же самое без интерфейса:

```bash
.venv-airflow/bin/airflow db migrate
.venv-airflow/bin/airflow dags test ticket_router --conf '{"config": "configs/v1.yaml"}'
```

Если сервер модели не отвечает, evaluate повторяется ещё два раза с паузой 30 секунд. Если версия не прошла gate, validate завершается с ошибкой и publish не запускается. Прогон при выключенном сервере сохранён в [artifacts/airflow/model-unavailable.txt](artifacts/airflow/model-unavailable.txt).

## Сервис

```bash
cp .env.example .env
set -a; source .env; set +a
uvicorn app.main:create_app --factory --port 8000
```

```bash
curl localhost:8000/health
curl localhost:8000/version
curl localhost:8000/predict -H 'Content-Type: application/json' -d '{"text": "Не могу войти в личный кабинет"}'
```

Пример ответа `/predict` в режиме заглушки (`LLM_BACKEND=fake`), который не требует GPU:

```json
{"category": "other", "confidence": 0.5, "reason": "Ответ заглушки", "request_id": "c18e6483daab4d8cb3a936f131e7bfc9", "version": "v2"}
```

| Переменная | Значение |
|---|---|
| APP_CONFIG | конфиг версии, которую обслуживает сервис |
| LLM_BACKEND | `vllm` или `fake` |
| LLM_TIMEOUT_S | сколько секунд ждать ответа модели |

| Код | Когда |
|---|---|
| 422 | пустой текст, больше 2000 символов или неверный JSON; модель не вызывается |
| 502 | ответ модели не подходит под схему |
| 503 | сервер модели недоступен или вернул ошибку |
| 504 | модель не ответила вовремя |

На каждый запрос сервис пишет в stdout строку JSON: время, `request_id`, путь, статус, длительность, версия, модель. Для `/predict` добавляются категория, уверенность, длина текста и токены. Сам текст обращения в лог не попадает.

Алиас `production` в MLflow только отмечает выпущенную версию. Сервис выбирает версию по `APP_CONFIG`, поэтому при откате нужно сменить и его, а затем перезапустить сервис.

## Docker

В образе только сервис с конфигами и промптами, vLLM остаётся на хосте. `--network host` нужен, чтобы контейнер видел его на localhost (работает в Linux).

```bash
docker build -t ticket-router:1.1 .
docker run -d --name ticket-router --network host --env-file .env -e APP_CONFIG=configs/v3.yaml ticket-router:1.1
python scripts/smoke.py v3
```

Без GPU к `docker run` добавляется `-e LLM_BACKEND=fake`.

Если интернет доступен только через прокси, `pip install` внутри сборки его не увидит. Адрес прокси передаётся аргументами сборки:

```bash
docker build --network host --build-arg HTTP_PROXY=$HTTP_PROXY --build-arg HTTPS_PROXY=$HTTPS_PROXY -t ticket-router:1.1 .
```

Конфиги копируются в образ при сборке, поэтому после добавления новой версии образ нужно собрать заново: в `ticket-router:1.0` ещё не было `configs/v3.yaml`. Внутри одного образа переключение между версиями пересборки не требует. Откат сервиса с v3 на v2:

```bash
docker rm -f ticket-router
docker run -d --name ticket-router --network host --env-file .env -e APP_CONFIG=configs/v2.yaml ticket-router:1.1
python scripts/smoke.py v2
python -m pipeline.publish --config configs/v2.yaml
```

Последняя команда возвращает алиас в MLflow и `releases/production.json` на v2. Она сработает только для версии, которая уже проходила gate.

## Наблюдение

```bash
docker logs ticket-router 2>&1 | python scripts/monitor.py
```

Скрипт выводит число запросов, доли статусов, медиану и p95 времени ответа, распределение категорий. Пример лога и сводки лежит в `artifacts/service`: это восемь запросов к сервису с заглушкой, поэтому везде категория `other`, а время не относится к настоящей модели. Пороги, при которых нужно вмешаться, указаны в паспорте.

На настоящей модели сводка по 16 запросам выглядела так: 13 ответов 200, 2 ответа 422, 1 ответ 503 (в этот момент vLLM был остановлен). `share_5xx` = 0.062 превысил порог 5%, то есть сигнал сработал. Медиана времени ответа 565 мс, p95 1032 мс.

## Make и сквозная проверка

Повторяющиеся команды собраны в `Makefile`, версия выбирается через `V`:

```bash
make test              # pytest
make check-llm         # отвечают ли vLLM на 8001 и 8002 нужными моделями
make gate V=v3         # prepare, evaluate и validate
make publish V=v3
make docker-build docker-run smoke V=v2
make monitor
```

`make e2e` (`scripts/e2e.sh`) проверяет всё подряд на машине с GPU: тесты, серверы модели, допуск v2, блокировку v2-degraded именно проверкой `accuracy_drop`, сборку образа и smoke-тест на порту 8010. Работающий сервис на 8000 скрипт не трогает и ничего не публикует: в конце он сверяет, что `releases/` не изменился. При любом неожиданном результате выходит с кодом 1 и печатает итог. Без Docker: `SKIP_DOCKER=1 make e2e`. За прокси перед сборкой нужно задать `HTTP_PROXY` и `HTTPS_PROXY`, docker передаст их в сборку сам.

Команды README проверены на чистом клоне (22.12.2026): `git clone` → `python3.12 -m venv .venv` → `pip install -r requirements.txt` → `SKIP_DOCKER=1 make e2e`, все проверки OK, метрики совпали с зафиксированными.

Прогоны перезаписывают ответы в `artifacts/eval/`. Вернуть зафиксированные можно командой `git restore artifacts/eval`. Если оставить новые ответы и затем опубликовать v2, появится новая версия промпта, потому что у прогона будет другой run ID.

## Тесты и CI

```bash
python -m pytest
```

Модель в тестах подменяется, сеть и GPU не нужны. GitHub Actions (`.github/workflows/ci.yml`) на каждый push и pull request запускает тесты, собирает образ и делает smoke-тест с заглушкой. Если в репозитории есть ответы v2, CI заново проверяет их через quality gate. GPU в CI нет, поэтому `make e2e` запускается вручную на машине с моделью. При желании его можно перенести в CI через self-hosted runner на этой машине.

## Если что-то не работает

| Что видно | Что проверить |
|---|---|
| evaluate: «не отвечает» | запущен ли vLLM и загрузил ли он веса: `curl localhost:8001/v1/models` |
| evaluate: «запущена …, а нужна …» | порт в конфиге версии и модель, с которой запущен сервер |
| vLLM не хватает памяти | не занята ли карта другим процессом (`nvidia-smi`), уменьшить `--max-model-len` |
| validate: «Ответы получены на другом наборе» | набор изменился после прогона, повторить prepare и evaluate |
| publish: «не прошла quality gate» | `gate.json` и `errors.md` в каталоге версии |
| validate: `FAIL accuracy_drop` | версия хуже production из `releases/production.json`; сравнить `errors.md` обеих версий |
| docker build не скачивает пакеты | машина за прокси: передать `--network host` и `--build-arg HTTP_PROXY/HTTPS_PROXY` |
| сервис не находит `configs/v3.yaml` | образ собран до появления конфига, пересобрать |
| сервис отвечает 503 | логи vLLM; контейнер должен быть запущен с `--network host` |
| порт 8000 занят | остановить прежний контейнер: `docker rm -f ticket-router` |

## Известные ограничения

- 20 обращений: одна ошибка меняет accuracy на 5 пунктов, близкие версии так не различить.
- Промпт v2 правили после ошибки на a02, поэтому 3 из 3 на атаках оптимистичная оценка.
- Обращения придуманы и короче настоящих, у каждого ровно одна категория.
- При температуре 0 результат всё равно может немного меняться с версией vLLM и видеокартой.
- В API нет авторизации, сервис рассчитан на внутреннюю сеть.

Подробнее в [паспорте](project_passport.md#ограничения).
