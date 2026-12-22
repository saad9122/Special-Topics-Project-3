"""The interface. Run it from this folder: streamlit run streamlit_app.py --server.address localhost"""

import hmac
import time
from datetime import datetime

import streamlit as st

# On Streamlit Community Cloud the settings come from its Secrets page. Loading them puts them in
# the environment, where app.config looks. On a laptop there are none, and .env is used.
st.secrets.load_if_toml_exists()

from app import store  # noqa: E402
from app.checkpointer import open_checkpointer  # noqa: E402
from app.config import settings  # noqa: E402
from app.graph import build_graph  # noqa: E402
from app.llm import make_llm  # noqa: E402
from app.service import DeskError, SupportDesk  # noqa: E402

EXAMPLES = [
    "Refund order ORD-1001 in full, the headphones are faulty.",
    "Cancel ORD-1002 and email the customer to confirm.",
    "Can Sara Malik still return her running shoes?",
]
DATABASES = {"postgres": "Neon Postgres", "redis": "local Redis"}
TITLES = {"issue_refund": "Issue a refund", "cancel_order": "Cancel an order", "send_email": "Send an email"}
LABELS = {"order_id": "Order ID", "amount": "Amount", "reason": "Reason", "subject": "Subject", "body": "Body"}

st.set_page_config(page_title="Support desk", page_icon=":material/support_agent:", layout="wide")


@st.cache_resource(show_spinner="Connecting to the database…")
def get_desk() -> SupportDesk:
    """One desk for the whole server. The connection stays open until the server stops."""
    store.init_store()
    if settings.demo_model:
        from tests.fakes import RefundDemoModel

        llm = RefundDemoModel()
    else:
        llm = make_llm()
    connection = open_checkpointer()
    desk = SupportDesk(build_graph(llm, connection.__enter__()), settings.checkpointer)
    desk.connection = connection  # keep a reference, or Python would close it
    return desk


def require_password() -> None:
    """Stop here until the visitor has typed the password. Without one set, nobody gets in."""
    if st.session_state.get("signed_in"):
        return
    password = settings.app_password.get_secret_value()
    if not password:
        st.error("Set APP_PASSWORD in backend/.env, or in Secrets when deployed. Then restart the app.")
        st.stop()
    _, middle, _ = st.columns([1, 2, 1])
    with middle, st.form("sign-in"):
        st.subheader("Support desk")
        typed = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            if hmac.compare_digest(typed.encode(), password.encode()):
                st.session_state.signed_in = True
                st.rerun()
            time.sleep(1)  # slows down guessing
            st.error("That password is not right.")
    st.stop()


def plain(text: str) -> str:
    """Streamlit reads $...$ as a formula, which would garble prices."""
    return text.replace("$", r"\$")


def clock(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone().strftime("%H:%M:%S")


def attempt(action, *args) -> None:
    """Run a desk action from a button, and keep its error for the next page draw."""
    try:
        action(*args)
    except DeskError as e:
        st.session_state.error = str(e)


def open_new(text: str) -> None:
    st.query_params["thread"] = desk.create(text)


def show_sidebar(current: str | None) -> None:
    with st.sidebar:
        st.title("Support desk")
        model = "scripted demo model (no LLM)" if settings.demo_model else settings.openrouter_model
        st.caption(f"Saved in {DATABASES[settings.checkpointer]}  \n{model}")
        if st.button("New request", icon=":material/add:", width="stretch"):
            st.query_params.clear()
            st.rerun()
        for t in desk.threads():
            kind = "primary" if t["thread_id"] == current else "tertiary"
            if st.button(plain(t["title"]), key=t["thread_id"], type=kind, width="stretch"):
                st.query_params["thread"] = t["thread_id"]
                st.rerun()


def show_messages(messages: list[dict]) -> None:
    for m in messages:
        if m["role"] == "agent":
            with st.container(border=True):
                st.caption(m["agent"])
                st.markdown(plain(m["text"]))
        else:
            with st.chat_message(m["role"]):
                st.markdown(plain(m["text"]))


def show_approval(thread_id: str, approval: dict) -> None:
    key, args, order = approval["action_id"], approval["args"], approval["order"]
    count = f" ({approval['position']} of {approval['total']})" if approval["total"] > 1 else ""
    with st.container(border=True):
        st.warning(f"Paused for your approval{count}", icon=":material/pause_circle:")
        st.subheader(TITLES.get(approval["tool"], approval["tool"]))
        if order:
            delivered = f" on {order['delivered_on']}" if order["delivered_on"] else ""
            st.caption(plain(
                f"{order['customer']}, {order['item']}. Total ${order['total']:.2f}, already refunded "
                f"${order['refunded']:.2f}, {order['status']}{delivered}."
            ))
        editing = st.toggle("Change the values first", key=f"edit-{key}")
        values = {}
        for name, value in args.items():
            label, field = LABELS.get(name, name), f"{name}-{key}"
            if not editing:
                shown = f"${value:.2f}" if name == "amount" else str(value)
                st.markdown(f"**{label}:** {plain(shown)}")
            elif name == "amount":
                values[name] = st.number_input(label, value=float(value), step=1.0, format="%.2f", key=field)
            elif name == "body":
                values[name] = st.text_area(label, value, key=field)
            else:
                values[name] = st.text_input(label, value, key=field)
        comment = st.text_input("Comment (optional)", key=f"comment-{key}")
        approve = {"action": "edit", "args": values} if editing else {"action": "approve"}
        yes, no, _ = st.columns([2, 1, 2])
        yes.button(
            "Approve with changes" if editing else "Approve", type="primary", width="stretch",
            on_click=attempt, args=(desk.resume, thread_id, key, {**approve, "comment": comment}),
        )
        no.button(
            "Reject", width="stretch",
            on_click=attempt, args=(desk.resume, thread_id, key, {"action": "reject", "comment": comment}),
        )


def load_history(thread_id: str, view: dict) -> list[dict]:
    """Reading the history is slow on Neon, so read it only when a run has stopped somewhere new."""
    version = (thread_id, view["checkpoint_id"], bool(view["approval"]))
    saved = st.session_state.get("history", {"version": None, "rows": []})
    if saved["version"] != version and not view["running"]:
        saved = {"version": version, "rows": desk.history(thread_id)}
        st.session_state.history = saved
    return saved["rows"] if saved["version"] and saved["version"][0] == thread_id else []


def show_details(thread_id: str | None, view: dict | None) -> None:
    audit_tab, checkpoint_tab, order_tab = st.tabs(["Audit log", "Checkpoints", "Orders"])
    with audit_tab:
        if not view or not view["audit_log"]:
            st.caption("Nothing yet. Send a request to start.")
        for e in view["audit_log"] if view else []:
            color = "orange" if e["actor"] == "human" else "gray"
            st.markdown(f":{color}-badge[{e['actor']}] **{e['event']}** :small[{clock(e['time'])}]")
            st.caption(plain(e["detail"]))
    with checkpoint_tab:
        rows = load_history(thread_id, view) if view else []
        if view and view["running"]:
            st.caption("The list updates when the run pauses or finishes.")
        elif not rows:
            st.caption("Nothing yet. Send a request to start.")
        if rows:
            st.dataframe(
                [{
                    "Step": r["step"], "Next": ", ".join(r["next"]) or "finished",
                    "Paused": "for approval" if r["waiting"] else "", "Time": clock(r["created_at"]),
                    "Checkpoint": r["checkpoint_id"],
                } for r in rows],
                hide_index=True,
            )
    with order_tab:
        st.dataframe(
            [{
                "Order": o["order_id"], "Customer": o["customer"], "Item": o["item"], "Status": o["status"],
                "Total": f"${o['total']:.2f}", "Refunded": f"${o['refunded']:.2f}",
            } for o in desk.orders()],
            hide_index=True,
        )
        st.button("Reset the sample orders", on_click=desk.reset_orders)


require_password()
try:
    desk = get_desk()
except Exception as e:  # a missing key or an unreachable database
    st.error(f"The app could not start. {type(e).__name__}: {plain(str(e))}")
    st.info("Check the settings in backend/.env or in Secrets. For Redis, also check that Docker is running. Then reload this page.")
    st.stop()

thread_id = st.query_params.get("thread")
view = None
if thread_id:
    try:
        view = desk.view(thread_id)
    except DeskError as e:
        st.session_state.error = str(e)
        st.query_params.clear()
        thread_id = None

show_sidebar(thread_id)
main, side = st.columns([3, 2], gap="large")
with main:
    if not view:
        st.header("What does the customer need?")
        st.write("The agents look up the order and the policy. Refunds, cancellations and emails wait for you.")
        for text in EXAMPLES:
            st.button(text, on_click=attempt, args=(open_new, text), width="stretch")
    else:
        show_messages(view["messages"])
        if view["approval"]:
            show_approval(thread_id, view["approval"])
        if view["running"]:
            st.info(f"Working: {', '.join(view['next']) or 'starting'}…", icon=":material/hourglass_top:")
        if view["error"]:
            st.error(view["error"])
        if view["stalled"]:
            st.button("Continue from the last checkpoint", on_click=attempt, args=(desk.retry, thread_id))
    if error := st.session_state.pop("error", None):
        st.error(plain(error))
with side:
    show_details(thread_id, view)

waiting = bool(view and (view["running"] or view["approval"]))
hint = "Decide on the action above first" if view and view["approval"] else "Describe the request"
if text := st.chat_input(hint, disabled=waiting):
    if thread_id:
        attempt(desk.send, thread_id, text)
    else:
        attempt(open_new, text)
    st.rerun()

# Each finished step is a saved checkpoint, so redrawing the page shows progress during a run.
if view and view["running"]:
    time.sleep(1)
    st.rerun()
