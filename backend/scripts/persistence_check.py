"""Prove that a paused approval survives the end of the program.

    python -m scripts.persistence_check redis
    python -m scripts.persistence_check postgres

Two separate Python processes share nothing but the database. The first one pauses at the
approval and exits. The second one loads the thread and approves it. The model is a scripted
stand-in, so this tests the checkpointer and not the LLM. The shop data is a temporary copy.
"""

import os
import subprocess
import sys
import tempfile
import uuid

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from app import store
from app.checkpointer import open_checkpointer
from app.graph import build_graph
from tests.fakes import RefundDemoModel


def child(phase: str, backend: str, thread_id: str) -> None:
    store.init_store()
    config = {"configurable": {"thread_id": thread_id}}
    with open_checkpointer(backend) as saver:
        graph = build_graph(RefundDemoModel(), saver)
        if phase == "pause":
            text = "Refund ORD-1001, it is faulty"
            graph.invoke({"messages": [HumanMessage(text)], "step_count": 0}, config, durability="sync")
        snap = graph.get_state(config)
        print(f"[{phase}] process {os.getpid()} | next={snap.next} | messages={len(snap.values['messages'])}"
              f" | refunded=${store.get_order('ORD-1001')['refunded']:.2f}")
        assert snap.interrupts, "the thread should be waiting for approval"
        if phase == "resume":
            graph.invoke(Command(resume={"action": "approve"}), config, durability="sync")
            snap = graph.get_state(config)
            print(f"[{phase}] approved | next={snap.next} | refunded=${store.get_order('ORD-1001')['refunded']:.2f}")
            print(f"[{phase}] checkpoints saved: {len(list(graph.get_state_history(config)))}")
            assert snap.next == () and store.get_order("ORD-1001")["refunded"] == 89.99
            saver.delete_thread(thread_id)  # remove this check's own thread


if __name__ == "__main__":
    if len(sys.argv) == 4:
        child(*sys.argv[1:])
        sys.exit()
    backend = sys.argv[1]
    thread = f"persistence-check-{uuid.uuid4()}"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        env = {**os.environ, "CHECKPOINTER": "redis", "STORE_PATH": os.path.join(tmp, "store.db")}
        # CHECKPOINTER=redis only keeps the shop in that temporary file. The checkpointer is chosen below.
        for phase in ("pause", "resume"):
            cmd = [sys.executable, "-m", "scripts.persistence_check", phase, backend, thread]
            subprocess.run(cmd, env=env, check=True, timeout=120)
    print(f"PASS: {backend}")
