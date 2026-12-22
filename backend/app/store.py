"""Simulated shop: sample orders, finished actions and the thread list.

No real money or email is involved. The tables are in Neon when CHECKPOINTER=postgres, and in a
local SQLite file otherwise. Both run the same SQL, except for the placeholder and the row lock.
"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta, timezone
from typing import Any

from app.config import settings
from app.db import get_pool

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS {p}orders (
      order_id TEXT PRIMARY KEY, customer TEXT, email TEXT, item TEXT, total DOUBLE PRECISION,
      refunded DOUBLE PRECISION DEFAULT 0, status TEXT, ordered_on TEXT, delivered_on TEXT)""",
    """CREATE TABLE IF NOT EXISTS {p}actions (
      action_id TEXT PRIMARY KEY, tool TEXT, args TEXT, result TEXT, done_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS {p}threads (
      thread_id TEXT PRIMARY KEY, title TEXT, backend TEXT, created_at TEXT)""",
]

# order_id, customer, email, item, total, status, ordered days ago, delivered days ago
SAMPLE = [
    ("ORD-1001", "Ayesha Khan", "ayesha@example.com", "Wireless headphones", 89.99, "delivered", 14, 9),
    ("ORD-1002", "Bilal Ahmed", "bilal@example.com", "Mechanical keyboard", 129.00, "processing", 1, None),
    ("ORD-1003", "Sara Malik", "sara@example.com", "Running shoes", 74.50, "delivered", 75, 70),
    ("ORD-1004", "Ayesha Khan", "ayesha@example.com", "USB-C charger", 24.99, "shipped", 4, None),
    ("ORD-1005", "Omar Raza", "omar@example.com", "Desk lamp", 45.00, "delivered", 20, 16),
]


class ActionError(Exception):
    """The shop's rules do not allow this action."""


class _Db:
    """One transaction. "{p}" becomes the table prefix, and "?" the database's placeholder."""

    def __init__(self, conn, postgres: bool):
        self._conn = conn
        self._postgres = postgres
        # locks the order row until the transaction ends; SQLite has locked everything already
        self.for_update = " FOR UPDATE" if postgres else ""

    def run(self, sql: str, params: tuple = ()) -> Any:
        sql = sql.replace("{p}", settings.table_prefix if self._postgres else "")
        return self._conn.execute(sql.replace("?", "%s") if self._postgres else sql, params)

    def rows(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        return [dict(r) for r in self.run(sql, params).fetchall()]

    def row(self, sql: str, params: tuple = ()) -> dict[str, Any] | None:
        found = self.rows(sql, params)
        return found[0] if found else None


@contextmanager
def _transaction() -> Iterator[_Db]:
    """Commit at the end, or undo everything if an error is raised."""
    if settings.checkpointer == "postgres":
        with get_pool().connection() as conn, conn.transaction():
            yield _Db(conn, postgres=True)
        return
    with closing(sqlite3.connect(settings.store_path, timeout=10, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield _Db(conn, postgres=False)
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")


def _add_samples(db: _Db) -> None:
    today = date.today()
    for oid, name, email, item, total, status, ordered, delivered in SAMPLE:
        db.run(
            "INSERT INTO {p}orders VALUES (?,?,?,?,?,0,?,?,?) ON CONFLICT DO NOTHING",
            (
                oid, name, email, item, total, status,
                str(today - timedelta(days=ordered)),
                str(today - timedelta(days=delivered)) if delivered is not None else None,
            ),
        )


def init_store() -> None:
    with _transaction() as db:
        for statement in SCHEMA:
            db.run(statement)
        _add_samples(db)


def reset_orders() -> None:
    """Restore the sample orders, with fresh dates. Threads and finished actions stay."""
    with _transaction() as db:
        db.run("DELETE FROM {p}orders")
        _add_samples(db)


def get_order(order_id: str) -> dict[str, Any] | None:
    with _transaction() as db:
        return db.row("SELECT * FROM {p}orders WHERE order_id = ?", (order_id.upper(),))


def find_orders(customer: str = "") -> list[dict[str, Any]]:
    like = f"%{customer.strip().lower()}%"
    with _transaction() as db:
        return db.rows(
            "SELECT * FROM {p}orders WHERE LOWER(customer) LIKE ? OR LOWER(email) LIKE ? ORDER BY order_id",
            (like, like),
        )


def check_action(tool: str, args: dict[str, Any], order: dict[str, Any] | None) -> None:
    """Raise ActionError when the shop's hard rules forbid the action."""
    if order is None:
        raise ActionError(f"Order {args['order_id']} does not exist.")
    if tool == "issue_refund":
        if order["status"] != "delivered":
            raise ActionError(f"Only delivered orders can be refunded; this one is {order['status']}.")
        left = round(order["total"] - order["refunded"], 2)
        if args["amount"] > left:
            raise ActionError(f"${args['amount']:.2f} is more than the ${left:.2f} left to refund.")
    if tool == "cancel_order" and order["status"] != "processing":
        raise ActionError(f"Only processing orders can be cancelled; this one is {order['status']}.")


def run_action(action_id: str, tool: str, args: dict[str, Any]) -> tuple[str, bool]:
    """Run an approved action exactly once. Returns (result, was_repeat).

    The action and its ID are saved in one transaction, so running the same
    action_id again returns the first result and changes nothing.
    """
    oid = args["order_id"]
    with _transaction() as db:
        # lock the order first, so two runs of the same action can't both pass the check below
        order = db.row("SELECT * FROM {p}orders WHERE order_id = ?" + db.for_update, (oid,))
        done = db.row("SELECT result FROM {p}actions WHERE action_id = ?", (action_id,))
        if done:
            return done["result"], True
        check_action(tool, args, order)
        if tool == "issue_refund":
            refunded = round(order["refunded"] + args["amount"], 2)
            db.run("UPDATE {p}orders SET refunded = ? WHERE order_id = ?", (refunded, oid))
            result = f"Refunded ${args['amount']:.2f} on {oid}."
        elif tool == "cancel_order":
            db.run("UPDATE {p}orders SET status = 'cancelled', refunded = total WHERE order_id = ?", (oid,))
            result = f"Cancelled {oid} and released the payment of ${order['total']:.2f}."
        elif tool == "send_email":
            result = f"Email '{args['subject']}' sent to {order['email']} (simulated)."
        else:
            raise ActionError(f"Unknown tool {tool}.")
        db.run(
            "INSERT INTO {p}actions (action_id, tool, args, result, done_at) VALUES (?,?,?,?,?)",
            (action_id, tool, json.dumps(args), result, _now()),
        )
        return result, False


# --- thread list shown in the sidebar -------------------------------------------


def add_thread(thread_id: str, title: str, backend: str) -> None:
    with _transaction() as db:
        db.run(
            "INSERT INTO {p}threads (thread_id, title, backend, created_at) VALUES (?,?,?,?)",
            (thread_id, title, backend, _now()),
        )


def list_threads(backend: str) -> list[dict[str, Any]]:
    with _transaction() as db:
        return db.rows("SELECT * FROM {p}threads WHERE backend = ? ORDER BY created_at DESC", (backend,))


def thread_exists(thread_id: str, backend: str) -> bool:
    with _transaction() as db:
        sql = "SELECT thread_id FROM {p}threads WHERE thread_id = ? AND backend = ?"
        return db.row(sql, (thread_id, backend)) is not None
