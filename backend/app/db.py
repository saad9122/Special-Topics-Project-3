import atexit
from functools import lru_cache

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import settings


@lru_cache(maxsize=1)
def get_pool() -> ConnectionPool:
    """The Neon connections, shared by the checkpointer and the shop. Open until Python exits."""
    url = settings.database_url.get_secret_value()
    if not url:
        raise RuntimeError("DATABASE_URL is empty. Add the Neon connection string.")
    # check: Neon sleeps when idle and drops connections, so test one before using it
    pool = ConnectionPool(
        url, min_size=1, max_size=5, open=True, check=ConnectionPool.check_connection,
        kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
    )
    atexit.register(pool.close)
    return pool
