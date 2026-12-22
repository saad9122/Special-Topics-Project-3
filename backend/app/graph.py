"""The supervisor graph.

START -> supervisor -> order_agent  -> supervisor
                    -> policy_agent -> supervisor
                    -> action_agent -> approval (interrupt) -> execute_action -> supervisor
                    -> END
"""

from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, interrupt
from pydantic import ValidationError

from app import prompts, store
from app.config import settings
from app.schemas import CRITICAL_TOOLS, ApprovalDecision, ApprovalRequest, Route
from app.state import SupportState, audit
from app.tools import critical_tool_specs, list_customer_orders, lookup_order, search_policy


def for_prompt(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Turn worker output into labelled reports, so every model call sees a simple chat
    that ends with a human message and has no tool calls without an answer."""
    view: list[AnyMessage] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            view.append(HumanMessage(m.text))
        elif isinstance(m, ToolMessage):
            view.append(HumanMessage(f"[report from action_agent] {m.text}"))
        elif isinstance(m, AIMessage) and m.name == "supervisor":
            view.append(AIMessage(m.text))
        elif isinstance(m, AIMessage) and not m.tool_calls:
            view.append(HumanMessage(f"[report from {m.name}] {m.text}"))
    return view


def action_id_for(message: AIMessage, call: dict[str, Any], config: RunnableConfig) -> str:
    """Stable across reruns, because the message is already saved in the checkpoint."""
    return f"{config['configurable']['thread_id']}:{message.id}:{call['id']}"


def describe(args: dict[str, Any]) -> str:
    return "; ".join(f"{k}: {v}" for k, v in args.items())


def build_graph(llm: BaseChatModel, checkpointer: BaseCheckpointSaver, max_steps: int | None = None):
    limit = max_steps or settings.max_steps
    router = llm.with_structured_output(Route)
    action_llm = llm.bind_tools(critical_tool_specs())
    # The workers inherit the parent checkpointer. checkpointer=False would crash here, because
    # LangGraph passes durability="sync" down to subgraphs.
    order_worker = create_agent(
        llm, [lookup_order, list_customer_orders],
        system_prompt=prompts.with_today(prompts.ORDER_AGENT),
    )
    policy_worker = create_agent(
        llm, [search_policy],
        system_prompt=prompts.with_today(prompts.POLICY_AGENT),
    )

    def supervisor(state: SupportState) -> dict[str, Any]:
        steps = state.get("step_count", 0)
        if steps >= limit:
            text = f"I stopped after {limit} steps without finishing. Please rephrase or narrow the request."
            return {
                "next_agent": "FINISH",
                "messages": [AIMessage(text, name="supervisor")],
                "audit_log": [audit("supervisor", "step limit", text)],
            }
        route = router.invoke(
            [SystemMessage(prompts.with_today(prompts.SUPERVISOR)), *for_prompt(state["messages"])]
        )
        if not isinstance(route, Route):
            raise ValueError("The model did not return a valid route.")
        update: dict[str, Any] = {
            "next_agent": route.next,
            "step_count": steps + 1,
            "audit_log": [audit("supervisor", f"route to {route.next}", route.reason)],
        }
        if route.order_id:
            update["order_id"] = route.order_id
        if route.next == "FINISH":
            update["messages"] = [AIMessage(route.reply or route.reason, name="supervisor")]
        return update

    def run_worker(name: str, worker, state: SupportState) -> dict[str, Any]:
        result = worker.invoke({"messages": for_prompt(state["messages"])}, {"recursion_limit": 12})
        used = [c["name"] for m in result["messages"] if isinstance(m, AIMessage) for c in m.tool_calls]
        # only the conclusion goes back to the shared state, not the worker's own tool chatter
        report = result["messages"][-1].text or "No answer was produced."
        return {
            "messages": [AIMessage(report, name=name)],
            "audit_log": [audit(name, "report", "tools used: " + (", ".join(used) or "none"))],
        }

    def order_agent(state: SupportState) -> dict[str, Any]:
        return run_worker("order_agent", order_worker, state)

    def policy_agent(state: SupportState) -> dict[str, Any]:
        return run_worker("policy_agent", policy_worker, state)

    def action_agent(state: SupportState) -> dict[str, Any]:
        """Propose critical tool calls. Impossible ones never reach the approver."""
        reply = action_llm.invoke(
            [SystemMessage(prompts.with_today(prompts.ACTION_AGENT)), *for_prompt(state["messages"])]
        )
        calls, problems = [], []
        for bad in reply.invalid_tool_calls:
            problems.append(f"{bad.get('name')}: the arguments were not valid JSON")
        for call in reply.tool_calls:
            try:
                args = CRITICAL_TOOLS[call["name"]].model_validate(call["args"]).model_dump()
                store.check_action(call["name"], args, store.get_order(args["order_id"]))
                calls.append({**call, "args": args})
            except KeyError:
                problems.append(f"{call['name']} is not a known tool")
            except (ValidationError, store.ActionError) as e:
                problems.append(f"{call['name']}: {e}")
        log = [audit("action_agent", "blocked proposal", p) for p in problems]
        log += [audit("action_agent", "proposed", f"{c['name']} ({describe(c['args'])})") for c in calls]
        if calls:
            message = AIMessage(reply.text, name="action_agent", tool_calls=calls)
        elif problems:
            message = AIMessage("Not possible. " + "; ".join(problems), name="action_agent")
        else:
            message = AIMessage(reply.text or "No action was proposed.", name="action_agent")
        return {"messages": [message], "decisions": [], "audit_log": log}

    def approval(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
        """Pause for a person, once per proposed call.

        After each resume this node reruns from its first line, and interrupt() returns the
        answers already given. So nothing here may have side effects.
        """
        message = state["messages"][-1]
        decisions, log = [], []
        for i, call in enumerate(message.tool_calls, start=1):
            request = ApprovalRequest(
                action_id=action_id_for(message, call, config),
                tool=call["name"],
                args=call["args"],
                order=store.get_order(call["args"]["order_id"]),
                position=i,
                total=len(message.tool_calls),
            )
            decision = ApprovalDecision.model_validate(interrupt(request.model_dump(mode="json")))
            args = call["args"]
            if decision.action == "edit":
                args = CRITICAL_TOOLS[call["name"]].model_validate(decision.args).model_dump()
            decisions.append({
                "action_id": request.action_id, "call_id": call["id"], "tool": call["name"],
                "action": decision.action, "args": args, "comment": decision.comment,
            })
            detail = f"{call['name']} ({describe(args)})" + (f" | {decision.comment}" if decision.comment else "")
            log.append(audit("human", decision.action, detail))
        return {"decisions": decisions, "audit_log": log}

    def execute_action(state: SupportState) -> dict[str, Any]:
        """The only node that runs critical tools."""
        messages, log = [], []
        for d in state["decisions"]:
            if d["action"] == "reject":
                text = f"A person REJECTED {d['tool']}. It was not run. Comment: {d['comment'] or 'none'}"
                event = "not run"
            else:
                try:
                    text, repeat = store.run_action(d["action_id"], d["tool"], d["args"])
                    event = "already done" if repeat else "executed"
                    if d["action"] == "edit":
                        text += " The approver changed the proposed values before approving."
                except store.ActionError as e:
                    text, event = f"{d['tool']} failed: {e}", "failed"
            messages.append(ToolMessage(text, tool_call_id=d["call_id"], name=d["tool"]))
            log.append(audit("execute_action", event, text))
        return {"messages": messages, "decisions": [], "audit_log": log}

    retry = RetryPolicy(max_attempts=3, initial_interval=2.0, retry_on=Exception)
    g = StateGraph(SupportState)
    g.add_node("supervisor", supervisor, retry_policy=retry)
    g.add_node("order_agent", order_agent, retry_policy=retry)
    g.add_node("policy_agent", policy_agent, retry_policy=retry)
    g.add_node("action_agent", action_agent, retry_policy=retry)
    g.add_node("approval", approval)
    g.add_node("execute_action", execute_action)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges(
        "supervisor", lambda s: s["next_agent"],
        {"order_agent": "order_agent", "policy_agent": "policy_agent",
         "action_agent": "action_agent", "FINISH": END},
    )
    g.add_edge("order_agent", "supervisor")
    g.add_edge("policy_agent", "supervisor")
    g.add_conditional_edges(
        "action_agent", lambda s: "approval" if s["messages"][-1].tool_calls else "supervisor",
        ["approval", "supervisor"],
    )
    g.add_edge("approval", "execute_action")
    g.add_edge("execute_action", "supervisor")
    return g.compile(checkpointer=checkpointer)
