"""Everything the interface needs, with no interface code in it."""

import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command
from pydantic import ValidationError

from app import store
from app.schemas import CRITICAL_TOOLS, ApprovalDecision

log = logging.getLogger("support-desk")


class DeskError(Exception):
    """A request that can't be done now. The message is shown to the user."""


class SupportDesk:
    """Runs threads in the background, so a page reload never cuts a run short."""

    def __init__(self, graph, backend: str):
        self.graph = graph
        self.backend = backend
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="desk")
        self._guard = threading.Lock()
        self._running: set[str] = set()
        self._errors: dict[str, str] = {}
        self._known: set[str] = set()  # threads that exist
        self._cache: dict[str, tuple[float, Any]] = {}

    # --- reading ------------------------------------------------------------

    def threads(self) -> list[dict[str, Any]]:
        return self._cached("threads", lambda: store.list_threads(self.backend))

    def orders(self) -> list[dict[str, Any]]:
        return self._cached("orders", store.find_orders)

    def _cached(self, name: str, read: Callable[[], Any]) -> Any:
        """The page is redrawn often and Neon is far away, so keep lists for up to 30 seconds."""
        saved = self._cache.get(name)
        if not saved or time.monotonic() - saved[0] > 30:
            saved = self._cache[name] = (time.monotonic(), read())
        return saved[1]

    def view(self, thread_id: str) -> dict[str, Any]:
        # read "running" first: if the run ends in between, we only refresh once more
        running = thread_id in self._running
        snap = self.graph.get_state(self._config(thread_id))
        approval = self._pending(snap)
        return {
            "messages": [self._message(m) for m in snap.values.get("messages", [])],
            "approval": None if running else approval,
            "audit_log": snap.values.get("audit_log", []),
            "next": list(snap.next),
            "checkpoint_id": snap.config["configurable"].get("checkpoint_id"),
            "running": running,
            # work is left, nobody is doing it and no person is needed: a run failed or was cut off
            "stalled": bool(snap.next) and not approval and not running,
            "error": None if running else self._errors.get(thread_id),
        }

    def history(self, thread_id: str) -> list[dict[str, Any]]:
        return [
            {
                "checkpoint_id": s.config["configurable"]["checkpoint_id"],
                "created_at": s.created_at,
                "step": (s.metadata or {}).get("step"),
                "next": list(s.next),
                "waiting": bool(s.interrupts),
            }
            for s in self.graph.get_state_history(self._config(thread_id), limit=100)
        ]

    # --- acting ---------------------------------------------------------------

    def create(self, text: str) -> str:
        """Register a new thread and send its first message."""
        thread_id = str(uuid.uuid4())
        store.add_thread(thread_id, " ".join(text.split())[:60], self.backend)
        self._cache.clear()
        self.send(thread_id, text)
        return thread_id

    def reset_orders(self) -> None:
        store.reset_orders()
        self._cache.clear()

    def send(self, thread_id: str, text: str) -> None:
        def make_input(snap):
            if snap.interrupts:
                raise DeskError("An action is waiting for approval. Decide on it first.")
            if "execute_action" in snap.next:
                raise DeskError("An approved action has not finished. Continue it first.")
            return {"messages": [HumanMessage(text)], "step_count": 0}

        self._start(thread_id, make_input)

    def resume(self, thread_id: str, action_id: str, decision: dict[str, Any]) -> None:
        def make_input(snap):
            request = self._pending(snap)
            if not request:
                raise DeskError("Nothing is waiting for approval.")
            if request["action_id"] != action_id:
                raise DeskError("This approval is out of date. Look at the current one.")
            try:
                checked = ApprovalDecision.model_validate(decision)
                if checked.action == "edit":
                    args = CRITICAL_TOOLS[request["tool"]].model_validate(checked.args).model_dump()
                    store.check_action(request["tool"], args, store.get_order(args["order_id"]))
            except ValidationError as e:
                first = e.errors()[0]
                raise DeskError(f"{'.'.join(map(str, first['loc']))}: {first['msg']}") from e
            except store.ActionError as e:
                raise DeskError(str(e)) from e
            return Command(resume=checked.model_dump())

        self._start(thread_id, make_input)

    def retry(self, thread_id: str) -> None:
        def make_input(snap):
            if snap.interrupts or not snap.next:
                raise DeskError("There is nothing to continue.")
            return None  # None continues from the last checkpoint

        self._start(thread_id, make_input)

    # --- helpers --------------------------------------------------------------

    def _start(self, thread_id: str, make_input: Callable[[Any], Any]) -> None:
        """Check the request now, then advance the thread in the background."""
        config = self._config(thread_id)
        with self._guard:
            if thread_id in self._running:
                raise DeskError("This thread is already running.")
            self._running.add(thread_id)
        try:
            graph_input = make_input(self.graph.get_state(config))
            self._errors.pop(thread_id, None)
            self._pool.submit(self._run, thread_id, graph_input, config)
        except BaseException:
            self._running.discard(thread_id)
            raise

    def _run(self, thread_id: str, graph_input: Any, config: dict[str, Any]) -> None:
        try:
            # durability="sync": each step is saved before the next one starts
            self.graph.invoke(graph_input, config, durability="sync")
        except Exception as e:
            log.exception("Run failed")
            self._errors[thread_id] = (
                f"The run failed ({type(e).__name__}). Finished steps are saved, so you can continue."
            )
        finally:
            self._cache.clear()  # orders may have changed
            self._running.discard(thread_id)

    def _config(self, thread_id: str) -> dict[str, Any]:
        if thread_id not in self._known:
            if not store.thread_exists(thread_id, self.backend):
                raise DeskError("This thread does not exist in this database.")
            self._known.add(thread_id)
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}

    @staticmethod
    def _pending(snap) -> dict[str, Any] | None:
        return snap.interrupts[0].value if snap.interrupts else None

    @staticmethod
    def _message(m) -> dict[str, Any]:
        if isinstance(m, HumanMessage):
            return {"role": "user", "agent": None, "text": m.text}
        if isinstance(m, ToolMessage):
            return {"role": "agent", "agent": "execute_action", "text": m.text}
        assert isinstance(m, AIMessage)
        text = m.text or "Proposed: " + ", ".join(c["name"] for c in m.tool_calls)
        return {"role": "assistant" if m.name == "supervisor" else "agent", "agent": m.name, "text": text}
