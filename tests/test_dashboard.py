"""Headless smoke tests for the Streamlit dashboard using Streamlit's AppTest."""

import os

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

APP = os.path.join(os.path.dirname(__file__), "..", "app", "dashboard.py")


@pytest.fixture(scope="module")
def app():
    at = st_testing.AppTest.from_file(APP, default_timeout=180)
    at.run()
    return at


def test_dashboard_loads_without_errors(app):
    assert not app.exception
    assert [t.label for t in app.tabs] == [
        "Benchmark results", "Run an experiment", "Explain a flag", "Privacy calculator",
    ]


def test_privacy_calculator_updates(app):
    banks = next(n for n in app.number_input if n.label == "Banks (equal size)")
    eps_before = next(m for m in app.metric if m.label == "Bank-level ε").value
    banks.set_value(1000).run()
    eps_after = next(m for m in app.metric if m.label == "Bank-level ε").value
    assert not app.exception
    assert float(eps_after.replace(",", "")) < float(eps_before.replace(",", ""))


def test_train_then_explain(app):
    next(s for s in app.slider if s.label == "Centralized epochs").set_value(10)
    next(s for s in app.slider if s.label == "Rounds").set_value(2)
    next(b for b in app.button if b.label == "Train").click().run()
    assert not app.exception
    assert any(m.label == "PR-AUC" for m in app.metric)

    next(b for b in app.button if b.label == "Explain").click().run()
    assert not app.exception
