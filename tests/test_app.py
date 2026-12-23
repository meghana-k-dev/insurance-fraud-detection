"""Smoke test: the Streamlit app starts and every page renders without an exception."""
import pytest
from streamlit.testing.v1 import AppTest

import config
from src.predict import model_usable

PAGES = ["Dashboard", "Dataset Explorer", "Train and Evaluate Models",
         "Predict New Claim", "Prediction History", "About the Project"]


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page):
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60)
    at.session_state["page"] = page
    at.run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.skipif(not model_usable(), reason="train a model first (python -m src.train)")
def test_predict_button_runs_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HISTORY_PATH", tmp_path / "h.csv")
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60)
    at.session_state["page"] = "Predict New Claim"
    at.run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Fraud probability" in m.label for m in at.metric)
