"""prepare → evaluate → validate → publish для выбранной версии. Запуск вручную."""

from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

ROOT = Path(__file__).resolve().parents[1]


def step(name, args="", **options):
    # Шаги выполняются в окружении проекта, у Airflow оно своё
    return BashOperator(task_id=name, bash_command=f".venv/bin/python -m pipeline.{name} {args}", cwd=str(ROOT), **options)


with DAG(
    "ticket_router",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    max_active_runs=1,
    params={"config": Param("configs/v2.yaml", enum=["configs/v1.yaml", "configs/v2.yaml", "configs/v2-degraded.yaml"])},
):
    config = "--config {{ params.config }}"
    prepare = step("prepare")
    # Повторы на случай, если сервер модели ещё загружается
    evaluate = step("evaluate", config, retries=2, retry_delay=timedelta(seconds=30))
    validate = step("validate", config)
    publish = step("publish", config)
    prepare >> evaluate >> validate >> publish
