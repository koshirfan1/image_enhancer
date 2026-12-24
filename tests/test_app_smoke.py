"""Smoke test: the whole Streamlit app must render without exceptions (no models are loaded)."""
import os

from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def _errors(at):
    return [e.value for e in at.exception]


def test_app_renders():
    at = AppTest.from_file(APP, default_timeout=90).run()
    assert not at.exception, _errors(at)
    assert len(at.tabs) >= 4


def test_presets_and_quality_apply_without_errors():
    at = AppTest.from_file(APP, default_timeout=90).run()
    for name in list(at.sidebar.selectbox(key="preset").options):
        at.sidebar.selectbox(key="preset").select(name).run()
        assert not at.exception, (name, _errors(at))
    for tier in ("Fast", "Balanced", "Max"):
        at.sidebar.selectbox(key="quality_tier").select(tier).run()
        assert not at.exception, (tier, _errors(at))
