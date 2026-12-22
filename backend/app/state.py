import operator
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AuditEntry(TypedDict):
    time: str
    actor: str
    event: str
    detail: str


class SupportState(TypedDict, total=False):
    """Shared state. Plain dicts only, so both checkpointers can store it."""

    messages: Annotated[list[AnyMessage], add_messages]
    next_agent: str
    order_id: str | None
    step_count: int
    decisions: list[dict[str, Any]]
    # operator.add appends: a node can add entries but never erase old ones
    audit_log: Annotated[list[AuditEntry], operator.add]


def audit(actor: str, event: str, detail: str) -> AuditEntry:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return {"time": now, "actor": actor, "event": event, "detail": detail}
