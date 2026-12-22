"""Pydantic schemas: routing, tool inputs, and the approval request/decision."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

WorkerName = Literal["order_agent", "policy_agent", "action_agent"]


class Route(BaseModel):
    """Choose which worker acts next, or finish and answer the user."""

    next: Literal["order_agent", "policy_agent", "action_agent", "FINISH"] = Field(
        description="The worker to call next, or FINISH when the request is handled."
    )
    reason: str = Field(description="One short sentence explaining the choice.")
    order_id: str | None = Field(
        default=None, description="The order being discussed, such as ORD-1001, if known."
    )
    reply: str | None = Field(
        default=None, description="Only with FINISH: the complete answer shown to the user."
    )


# --- inputs of the critical tools ---------------------------------------------


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IssueRefundInput(ToolInput):
    """Refund money to the customer for a delivered order."""

    order_id: str = Field(pattern=r"^ORD-\d{4}$", description="Order ID, such as ORD-1001.")
    amount: float = Field(gt=0, description="Amount to refund, in US dollars.")
    reason: str = Field(min_length=3, description="Why the refund is due.")


class CancelOrderInput(ToolInput):
    """Cancel an order that has not shipped yet and release its payment."""

    order_id: str = Field(pattern=r"^ORD-\d{4}$", description="Order ID, such as ORD-1001.")
    reason: str = Field(min_length=3, description="Why the order is being cancelled.")


class SendEmailInput(ToolInput):
    """Send an email to the customer who placed an order."""

    order_id: str = Field(pattern=r"^ORD-\d{4}$", description="Order ID, such as ORD-1001.")
    subject: str = Field(min_length=3, max_length=120)
    body: str = Field(min_length=10, max_length=2000)


CRITICAL_TOOLS: dict[str, type[ToolInput]] = {
    "issue_refund": IssueRefundInput,
    "cancel_order": CancelOrderInput,
    "send_email": SendEmailInput,
}


# --- manual approval ------------------------------------------------------------


class ApprovalRequest(BaseModel):
    """What interrupt() sends to the person who must decide."""

    action_id: str
    tool: str
    args: dict[str, Any]
    order: dict[str, Any] | None = None
    position: int = 1
    total: int = 1


class ApprovalDecision(BaseModel):
    """What Command(resume=...) sends back."""

    action: Literal["approve", "edit", "reject"]
    args: dict[str, Any] | None = Field(default=None, description="New arguments, for edit.")
    comment: str = ""

    @model_validator(mode="after")
    def edit_needs_args(self) -> "ApprovalDecision":
        if self.action == "edit" and not self.args:
            raise ValueError("An edit needs the new arguments.")
        return self
