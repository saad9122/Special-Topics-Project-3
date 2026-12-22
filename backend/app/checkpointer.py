from collections.abc import Iterator
from contextlib import contextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.redis import RedisSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import settings


@contextmanager
def open_checkpointer(backend: str | None = None) -> Iterator[BaseCheckpointSaver]:
    """Open the chosen checkpointer and create its tables or indexes if needed."""
    backend = backend or settings.checkpointer
    if backend == "postgres":
        url = settings.database_url.get_secret_value()
        if not url:
            raise RuntimeError("DATABASE_URL is empty. Add the Neon connection string to backend/.env.")
        # check: Neon sleeps when idle and drops connections, so test one before using it
        with ConnectionPool(
            url, min_size=1, max_size=5, check=ConnectionPool.check_connection,
            kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
        ) as pool:
            saver = PostgresSaver(pool)
            saver.setup()
            yield saver
    else:
        with RedisSaver.from_conn_string(settings.redis_url.get_secret_value()) as saver:
            saver.setup()
            yield saver
