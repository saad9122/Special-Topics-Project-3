import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app import store
from app.graph import build_graph
from tests.fakes import ScriptedModel, call, route

REFUND = {"order_id": "ORD-1001", "amount": 50.0, "reason": "Faulty item"}
CFG = {"configurable": {"thread_id": "t1"}}


def start(script, text="Refund ORD-1001", **kw):
    model = ScriptedModel(script=script)
    graph = build_graph(model, InMemorySaver(), **kw)
    graph.invoke({"messages": [HumanMessage(text)], "step_count": 0}, CFG, durability="sync")
    return graph, model


def refunded(order_id="ORD-1001"):
    return store.get_order(order_id)["refunded"]


def test_supervisor_routes_to_each_reader_then_finishes():
    graph, _ = start([
        route("order_agent"), call("lookup_order", {"order_id": "ORD-1001"}), AIMessage("Delivered."),
        route("policy_agent"), call("search_policy", {"query": "refunds"}), AIMessage("30 days."),
        route("FINISH", "All good."),
    ])
    state = graph.get_state(CFG)
    assert state.next == ()
    assert [m.name for m in state.values["messages"][1:]] == ["order_agent", "policy_agent", "supervisor"]
    assert state.values["messages"][-1].text == "All good."
    assert state.values["step_count"] == 3


def test_critical_tool_waits_for_approval_then_runs():
    graph, _ = start([route("action_agent"), call("issue_refund", REFUND), route("FINISH", "Refunded.")])
    snap = graph.get_state(CFG)
    assert snap.next == ("approval",)
    assert snap.interrupts[0].value["tool"] == "issue_refund"
    assert refunded() == 0  # nothing has happened yet
    graph.invoke(Command(resume={"action": "approve"}), CFG, durability="sync")
    assert refunded() == 50
    assert graph.get_state(CFG).next == ()


def test_edit_runs_the_edited_arguments():
    graph, _ = start([route("action_agent"), call("issue_refund", REFUND), route("FINISH", "ok")])
    graph.invoke(Command(resume={"action": "edit", "args": {**REFUND, "amount": 20}}), CFG, durability="sync")
    assert refunded() == 20


def test_reject_runs_nothing_and_tells_the_supervisor():
    graph, model = start([route("action_agent"), call("issue_refund", REFUND), route("FINISH", "Rejected.")])
    graph.invoke(Command(resume={"action": "reject", "comment": "Need a photo"}), CFG, durability="sync")
    assert refunded() == 0
    assert "REJECTED" in model.seen[-1][-1].text and "Need a photo" in model.seen[-1][-1].text


def test_two_actions_are_decided_one_by_one():
    email = {"order_id": "ORD-1001", "subject": "Your refund", "body": "We refunded your order."}
    both = AIMessage("", tool_calls=[
        {"name": "issue_refund", "args": REFUND, "id": "a"},
        {"name": "send_email", "args": email, "id": "b"},
    ])
    graph, _ = start([route("action_agent"), both, route("FINISH", "ok")])
    first = graph.get_state(CFG).interrupts[0].value
    graph.invoke(Command(resume={"action": "approve"}), CFG, durability="sync")
    second = graph.get_state(CFG).interrupts[0].value
    assert (first["tool"], second["tool"]) == ("issue_refund", "send_email")
    assert first["action_id"] != second["action_id"]
    assert refunded() == 0  # nothing runs until every decision is made
    graph.invoke(Command(resume={"action": "reject"}), CFG, durability="sync")
    assert refunded() == 50
    human = [e["event"] for e in graph.get_state(CFG).values["audit_log"] if e["actor"] == "human"]
    assert human == ["approve", "reject"]


def test_replaying_the_execute_step_does_not_refund_twice():
    graph, model = start([route("action_agent"), call("issue_refund", REFUND), route("FINISH", "ok")])
    graph.invoke(Command(resume={"action": "approve"}), CFG, durability="sync")
    before = next(s for s in graph.get_state_history(CFG) if s.next == ("execute_action",))
    model.script.append(route("FINISH", "again"))
    graph.invoke(None, before.config, durability="sync")  # run the same approved step again
    assert refunded() == 50
    assert graph.get_state(CFG).values["audit_log"][-2]["event"] == "already done"


@pytest.mark.parametrize("name,args,expected", [
    ("issue_refund", {**REFUND, "amount": 500}, "more than"),
    ("issue_refund", {**REFUND, "amount": -5}, "greater than 0"),
    ("cancel_order", {"order_id": "ORD-1004", "reason": "Changed mind"}, "Only processing"),
    ("delete_everything", {}, "not a known tool"),
])
def test_impossible_actions_never_reach_the_approver(name, args, expected):
    graph, model = start([route("action_agent"), call(name, args), route("FINISH", "Not possible.")])
    assert graph.get_state(CFG).next == ()
    assert expected in model.seen[-1][-1].text


def test_step_limit_stops_a_loop():
    graph, _ = start([route("order_agent"), AIMessage("x"), route("order_agent"), AIMessage("x")], max_steps=2)
    assert "stopped after 2 steps" in graph.get_state(CFG).values["messages"][-1].text


def test_threads_do_not_share_state():
    graph, model = start([route("FINISH", "one"), route("FINISH", "two")])
    other = {"configurable": {"thread_id": "t2"}}
    graph.invoke({"messages": [HumanMessage("hi")], "step_count": 0}, other)
    assert len(graph.get_state(CFG).values["messages"]) == 2
    assert len(graph.get_state(other).values["messages"]) == 2
