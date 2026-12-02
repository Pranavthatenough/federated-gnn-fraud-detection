"""Headless smoke tests for the Streamlit dashboard using Streamlit's AppTest."""

import os

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
pytest.importorskip("plotly")

APP = os.path.join(os.path.dirname(__file__), "..", "app", "dashboard.py")


def open_app(page=None):
    at = st_testing.AppTest.from_file(APP, default_timeout=300)
    at.session_state["num_nodes"] = 3000
    at.run()
    if page:
        at.switch_page(page).run()
    assert not at.exception, at.exception
    return at


def test_overview_shows_fraud_ring_and_findings():
    at = open_app()
    assert at.title[0].value.startswith("Catching fraud rings")
    assert any("illicit transactions across time steps" in m.value for m in at.markdown)


@pytest.mark.parametrize("study", ["models", "attacks", "mismatch", "privacy"])
def test_benchmark_studies_render(study):
    at = open_app("views/benchmarks.py")
    control = next(s for s in at.get("button_group") if "Study" in str(s.proto.label))
    control.set_value(study).run()
    assert not at.exception


def test_privacy_calculator_responds():
    at = open_app("views/privacy.py")
    before = next(m.value for m in at.markdown if "ε =" in m.value and "eps" in m.value)
    next(s for s in at.select_slider if s.label == "Banks taking part").set_value(1024).run()
    after = next(m.value for m in at.markdown if "ε =" in m.value and "eps" in m.value)
    assert not at.exception
    assert before != after


def test_train_then_investigate():
    at = open_app("views/train.py")
    next(s for s in at.slider if s.label == "Training rounds").set_value(3).run()
    next(r for r in at.radio if r.label == "Compare against").set_value("federated").run()
    next(b for b in at.button if b.label == "Train").click().run()
    assert not at.exception
    assert any(m.label == "Federated PR-AUC" for m in at.metric)

    at.switch_page("views/investigate.py").run()
    assert not at.exception
    assert any(m.value.startswith("#### Transaction") for m in at.markdown)


def test_investigate_offers_quick_model_when_empty():
    at = open_app("views/investigate.py")
    assert any(b.label == "Train a quick model" for b in at.button)
