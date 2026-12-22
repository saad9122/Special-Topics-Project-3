"""Drives the real Streamlit page, without a browser."""

import time
from contextlib import contextmanager

import pytest
import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from streamlit.testing.v1 import AppTest

from app import checkpointer, store
from app.config import BACKEND_DIR, settings
from pydantic import SecretStr


@pytest.fixture
def page(monkeypatch):
    @contextmanager
    def memory(backend=None):
        yield InMemorySaver()

    monkeypatch.setattr(checkpointer, "open_checkpointer", memory)
    monkeypatch.setattr(settings, "demo_model", True)
    monkeypatch.setattr(settings, "app_password", SecretStr("test-only"))
    st.cache_resource.clear()
    page = AppTest.from_file(str(BACKEND_DIR / "streamlit_app.py"), default_timeout=30).run()
    assert not page.chat_input  # nothing is shown before the password
    page.text_input[0].set_value("wrong")
    press(page, "Sign in")
    assert not page.chat_input and "not right" in page.error[0].value
    page.text_input[0].set_value("test-only")
    press(page, "Sign in")
    assert page.chat_input
    yield page
    st.cache_resource.clear()


def press(page, label):
    next(b for b in page.button if b.label == label).click()
    page.run()
    assert not page.exception
    return page


def wait_for(page, label):
    deadline = time.monotonic() + 20
    while label not in [b.label for b in page.button]:
        assert time.monotonic() < deadline, f"no {label} button"
        page.run()


def start_refund(page):
    press(page, "Refund order ORD-1001 in full, the headphones are faulty.")
    wait_for(page, "Approve")


def test_approve(page):
    start_refund(page)
    assert page.chat_input[0].disabled
    press(page, "Approve")
    assert store.get_order("ORD-1001")["refunded"] == 89.99
    assert not page.chat_input[0].disabled


def test_edit(page):
    start_refund(page)
    page.toggle[0].set_value(True).run()
    page.number_input[0].set_value(999.0).run()
    press(page, "Approve with changes")
    assert any("more than" in e.value for e in page.error)
    page.number_input[0].set_value(40.0).run()
    press(page, "Approve with changes")
    assert store.get_order("ORD-1001")["refunded"] == 40


def test_reject(page):
    start_refund(page)
    press(page, "Reject")
    assert store.get_order("ORD-1001")["refunded"] == 0
    assert any("REJECTED" in m.value for m in page.markdown)


def test_no_password_set_means_no_access(page, monkeypatch):
    monkeypatch.setattr(settings, "app_password", SecretStr(""))
    fresh = AppTest.from_file(str(BACKEND_DIR / "streamlit_app.py"), default_timeout=30).run()
    assert not fresh.chat_input and "APP_PASSWORD" in fresh.error[0].value
