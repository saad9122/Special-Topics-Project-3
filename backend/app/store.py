"""Simulated shop: sample orders in SQLite. No real money or email is involved."""

import json
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from app.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
  order_id TEXT PRIMARY KEY, customer TEXT, email TEXT, item TEXT, total REAL,
  refunded REAL DEFAULT 0, status TEXT, ordered_on TEXT, delivered_on TEXT);
CREATE TABLE IF NOT EXISTS actions (
  action_id TEXT PRIMARY KEY, tool TEXT, args TEXT, result TEXT,
  done_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS threads (
  thread_id TEXT PRIMARY KEY, title TEXT, backend TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""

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


def _connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or settings.store_path
    # isolation_level=None: transactions are started explicitly in run_action
    conn = sqlite3.connect(path, timeout=10, isolation_level=None)
    conn.row_factory = sqlite3.Row
    return conn


def init_store() -> None:
    with closing(_connect()) as conn:
        conn.executescript(SCHEMA)
        today = date.today()
        for oid, name, email, item, total, status, ordered, delivered in SAMPLE:
            conn.execute(
                "INSERT OR IGNORE INTO orders VALUES (?,?,?,?,?,0,?,?,?)",
                (
                    oid, name, email, item, total, status,
                    str(today - timedelta(days=ordered)),
                    str(today - timedelta(days=delivered)) if delivered is not None else None,
                ),
            )


def get_order(order_id: str) -> dict[str, Any] | None:
    with closing(_connect()) as conn:
        row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id.upper(),)).fetchone()
    return dict(row) if row else None


def find_orders(customer: str = "") -> list[dict[str, Any]]:
    like = f"%{customer.strip()}%"
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT * FROM orders WHERE customer LIKE ? OR email LIKE ? ORDER BY order_id", (like, like)
        ).fetchall()
    return [dict(r) for r in rows]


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
    with closing(_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            done = conn.execute("SELECT result FROM actions WHERE action_id = ?", (action_id,)).fetchone()
            if done:
                conn.execute("ROLLBACK")
                return done["result"], True
            oid = args["order_id"]
            row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (oid,)).fetchone()
            order = dict(row) if row else None
            check_action(tool, args, order)
            if tool == "issue_refund":
                conn.execute(
                    "UPDATE orders SET refunded = ROUND(refunded + ?, 2) WHERE order_id = ?",
                    (args["amount"], oid),
                )
                result = f"Refunded ${args['amount']:.2f} on {oid}."
            elif tool == "cancel_order":
                conn.execute(
                    "UPDATE orders SET status = 'cancelled', refunded = total WHERE order_id = ?", (oid,)
                )
                result = f"Cancelled {oid} and released the payment of ${order['total']:.2f}."
            elif tool == "send_email":
                result = f"Email '{args['subject']}' sent to {order['email']} (simulated)."
            else:
                raise ActionError(f"Unknown tool {tool}.")
            conn.execute(
                "INSERT INTO actions (action_id, tool, args, result) VALUES (?,?,?,?)",
                (action_id, tool, json.dumps(args), result),
            )
            conn.execute("COMMIT")
            return result, False
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise


# --- thread list shown in the sidebar -------------------------------------------


def add_thread(thread_id: str, title: str, backend: str) -> None:
    with closing(_connect()) as conn:
        conn.execute(
            "INSERT INTO threads (thread_id, title, backend) VALUES (?,?,?)", (thread_id, title, backend)
        )


def list_threads(backend: str) -> list[dict[str, Any]]:
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT * FROM threads WHERE backend = ? ORDER BY created_at DESC, rowid DESC", (backend,)
        ).fetchall()
    return [dict(r) for r in rows]


def thread_exists(thread_id: str, backend: str) -> bool:
    with closing(_connect()) as conn:
        return conn.execute(
            "SELECT 1 FROM threads WHERE thread_id = ? AND backend = ?", (thread_id, backend)
        ).fetchone() is not None
