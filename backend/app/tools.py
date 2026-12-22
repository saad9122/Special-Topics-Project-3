"""Read-only tools run freely. Critical tools are only described to the model here:
they run in the execute_action node, after a person has approved them."""

import json
import re

from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool

from app import store
from app.config import BACKEND_DIR
from app.schemas import CRITICAL_TOOLS


@tool
def lookup_order(order_id: str) -> str:
    """Get one order's customer, item, total, refunded amount, status and dates by its ID."""
    order = store.get_order(order_id)
    return json.dumps(order) if order else f"No order has the ID {order_id}."


@tool
def list_customer_orders(customer: str) -> str:
    """List the orders of a customer, found by name or email address."""
    if not customer.strip():
        return "Give a customer name or email."
    orders = store.find_orders(customer)
    return json.dumps(orders) if orders else f"No orders found for {customer}."


def _words(text: str) -> set[str]:
    # crude stemming, so "refunds" matches "refund" and "cancelled" matches "cancel"
    return {re.sub(r"(lation|led|ing|ed|s)$", "", w) for w in re.findall(r"[a-z]{3,}", text.lower())}


@tool
def search_policy(query: str) -> str:
    """Search the store policy. Returns the sections that best match the query."""
    text = (BACKEND_DIR / "data" / "policy.md").read_text(encoding="utf-8")
    sections = [s.strip() for s in text.split("## ") if s.strip()]
    wanted = _words(query)
    ranked = sorted(sections, key=lambda s: len(wanted & _words(s)), reverse=True)
    hits = [s for s in ranked if wanted & _words(s)][:3]
    return "\n\n".join(hits) or "No policy section matches. Topics: " + ", ".join(
        s.splitlines()[0] for s in sections
    )


def critical_tool_specs() -> list[dict]:
    specs = []
    for name, schema in CRITICAL_TOOLS.items():
        spec = convert_to_openai_tool(schema)
        spec["function"]["name"] = name
        specs.append(spec)
    return specs
