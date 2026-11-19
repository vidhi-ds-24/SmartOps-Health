"""Keep test experiment records separate from the project's real MLflow database."""

import mlflow
import pytest


@pytest.fixture(autouse=True)
def _ignore_dotenv(monkeypatch, tmp_path):
    """Point the LLM client at a non-existent `.env` so a developer's real `.env`, which may set
    SMARTOPS_LLM_MODE=live or hold a real key, never affects tests. Tests that need the loader
    (test_dotenv_loader_reads_env_file) call _load_dotenv explicitly with their own path."""
    from smartops.llm import client

    monkeypatch.setattr(client, "DEFAULT_DOTENV_PATH", tmp_path / "no-such-env")


@pytest.fixture(autouse=True)
def isolated_default_tracking(tmp_path, monkeypatch):
    from smartops import tracking

    uri = f"sqlite:///{(tmp_path / 'test-mlflow.db').as_posix()}"
    monkeypatch.setattr(tracking, "default_tracking_uri", lambda: uri)
    previous_uri = mlflow.get_tracking_uri()
    yield
    if mlflow.active_run() is not None:
        mlflow.end_run(status="KILLED")
    mlflow.set_tracking_uri(previous_uri)
