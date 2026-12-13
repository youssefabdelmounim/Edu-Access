"""UI smoke tests executed with Streamlit's built-in AppTest runner.

The app must never crash: when the API is unreachable it shows an error
message instead of raising.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_testing = pytest.importorskip("streamlit.testing.v1",
                               reason="streamlit >= 1.28 required")
AppTest = _testing.AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
PAGES = ["Indicateurs", "Tester une prédiction", "Modèle & métriques", "À propos"]


def _app():
    return AppTest.from_file(str(APP_PATH), default_timeout=120)


def test_app_starts_without_exception():
    app = _app()
    app.run()
    assert not app.exception, app.exception
    assert len(app.sidebar.radio) == 1


def test_all_pages_render():
    app = _app()
    app.run()
    for page in PAGES:
        app.sidebar.radio[0].set_value(page)
        app.run()
        assert not app.exception, f"{page}: {app.exception}"


def test_manual_prediction_form_submits():
    app = _app()
    app.run()
    app.sidebar.radio[0].set_value("Tester une prédiction")
    app.run()
    # the manual tab has a "Prédire" button among all buttons/tabs widgets
    buttons = [b for b in app.button]
    assert buttons, "no button found on the prediction page"
    # click the manual-prediction button if the API is up; otherwise the app
    # must still not crash (an error message is displayed instead)
    manual = [b for b in buttons if b.label == "Prédire"]
    assert manual, "Prédire button missing"
    manual[-1].click()
    app.run()
    assert not app.exception, app.exception
