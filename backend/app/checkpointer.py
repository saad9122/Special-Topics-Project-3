from collections.abc import Iterator
from contextlib import contextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.redis import RedisSaver

from app.config import settings
from app.db import get_pool


@contextmanager
def open_checkpointer(backend: str | None = None) -> Iterator[BaseCheckpointSaver]:
    """Open the chosen checkpointer and create its tables or indexes if needed."""
    backend = backend or settings.checkpointer
    if backend == "postgres":
        saver = PostgresSaver(get_pool())
        saver.setup()
        yield saver
    else:
        with RedisSaver.from_conn_string(settings.redis_url.get_secret_value()) as saver:
            saver.setup()
            yield saver
