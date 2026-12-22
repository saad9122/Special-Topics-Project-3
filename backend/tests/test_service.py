import time

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app import store
from app.graph import build_graph
from app.service import DeskError, SupportDesk
from tests.fakes import RefundDemoModel, ScriptedModel, route


def make_desk(model):
    return SupportDesk(build_graph(model, InMemorySaver()), "redis")


def settle(desk, thread_id):
    deadline = time.monotonic() + 20
    while (view := desk.view(thread_id))["running"]:
        assert time.monotonic() < deadline, "the run did not finish"
        time.sleep(0.01)
    return view


def test_full_refund():
    desk = make_desk(RefundDemoModel())
    tid = desk.create("Refund ORD-1001, it is faulty")
    ask = settle(desk, tid)["approval"]
    assert ask["args"]["amount"] == 89.99
    with pytest.raises(DeskError, match="waiting for approval"):
        desk.send(tid, "hello?")
    with pytest.raises(DeskError, match="out of date"):
        desk.resume(tid, "old", {"action": "approve"})
    with pytest.raises(DeskError, match="more than"):
        desk.resume(tid, ask["action_id"], {"action": "edit", "args": {**ask["args"], "amount": 999}})
    with pytest.raises(DeskError):
        desk.resume(tid, ask["action_id"], {"action": "edit"})
    assert desk.view(tid)["approval"]  # refused decisions leave the pause in place
    desk.resume(tid, ask["action_id"], {"action": "edit", "args": {**ask["args"], "amount": 40}})
    done = settle(desk, tid)
    assert done["approval"] is None and "40.00" in done["messages"][-1]["text"]
    assert store.get_order("ORD-1001")["refunded"] == 40
    with pytest.raises(DeskError, match="Nothing is waiting"):  # second click
        desk.resume(tid, ask["action_id"], {"action": "approve"})
    history = desk.history(tid)
    assert any(h["waiting"] for h in history) and history[0]["next"] == []


def test_failed_run_can_be_continued(monkeypatch):
    monkeypatch.setattr("langgraph.pregel._retry.time.sleep", lambda s: None)
    desk = make_desk(ScriptedModel(script=[RuntimeError("rate limit")] * 3 + [route("FINISH", "Hello.")]))
    tid = desk.create("hi")
    failed = settle(desk, tid)
    assert failed["stalled"] and "RuntimeError" in failed["error"]
    desk.retry(tid)
    done = settle(desk, tid)
    assert done["messages"][-1]["text"] == "Hello." and not done["stalled"] and not done["error"]


def test_unknown_thread():
    with pytest.raises(DeskError, match="does not exist"):
        make_desk(RefundDemoModel()).view("nope")
