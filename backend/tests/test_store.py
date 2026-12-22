"""The shop's rules, on SQLite and on Neon.

Neon is only used when TEST_NEON=1 is set. It works in tables of its own and drops them.
"""

import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from app import store
from app.config import settings
from app.db import get_pool

REFUND = {"order_id": "ORD-1001", "amount": 30.0, "reason": "Faulty item"}


@pytest.fixture(params=["sqlite", "neon"])
def shop(request, monkeypatch):
    if request.param == "sqlite":
        yield
        return
    if os.environ.get("TEST_NEON") != "1":
        pytest.skip("set TEST_NEON=1 to test on Neon")
    prefix = f"desk_test_{uuid.uuid4().hex[:8]}_"
    monkeypatch.setattr(settings, "checkpointer", "postgres")
    monkeypatch.setattr(settings, "table_prefix", prefix)
    store.init_store()
    yield
    with get_pool().connection() as conn:
        for table in ("orders", "actions", "threads"):
            conn.execute(f"DROP TABLE {prefix}{table}")


def test_shop(shop):
    assert len(store.find_orders()) == 5 and len(store.find_orders("AYESHA")) == 2
    # the same action, four times at once: it must run once
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: store.run_action("a1", "issue_refund", REFUND), range(4)))
    assert sorted(repeat for _, repeat in results) == [False, True, True, True]
    assert store.get_order("ORD-1001")["refunded"] == 30
    with pytest.raises(store.ActionError, match="more than"):
        store.run_action("a2", "issue_refund", {**REFUND, "amount": 60})
    assert store.get_order("ORD-1001")["refunded"] == 30
    store.init_store()  # a restart keeps the changes
    assert store.get_order("ORD-1001")["refunded"] == 30
    store.reset_orders()
    assert store.get_order("ORD-1001")["refunded"] == 0
    assert store.run_action("a1", "issue_refund", REFUND)[1]  # still remembered as done
    store.add_thread("t1", "First", "redis")
    store.add_thread("t2", "Second", "redis")
    assert [t["thread_id"] for t in store.list_threads("redis")] == ["t2", "t1"]
    assert store.thread_exists("t1", "redis") and not store.thread_exists("t1", "postgres")
