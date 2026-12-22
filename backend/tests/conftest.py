import pytest

from app import store
from app.config import settings


@pytest.fixture(autouse=True)
def temp_store(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "checkpointer", "redis")  # never touch Neon, whatever .env says
    monkeypatch.setattr(settings, "store_path", tmp_path / "store.db")
    store.init_store()
