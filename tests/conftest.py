import shutil

import mlflow
import pytest


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Копия проекта во временном каталоге, чтобы тесты не трогали artifacts/ и базу MLflow."""
    for folder in ("configs", "prompts", "eval"):
        shutil.copytree(folder, tmp_path / folder)
    shutil.copy("requirements.txt", tmp_path)
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
