from streamlit.testing.v1 import AppTest

from src.paths import ROOT
from src.retrieval import NO_ANSWER


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_chat_history_reset_and_rebuild():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception
    button(app, "How can I download a receipt?").click().run()
    assert len(app.chat_message) == 2
    assert app.session_state["history"][0]["reply"]["source"].heading == "Download a receipt"
    app.chat_input[0].set_value("Who designed your logo?").run()
    assert len(app.chat_message) == 4
    assert app.session_state["history"][-1]["reply"]["answer"] == NO_ANSWER
    button(app, "Rebuild document index").click().run()
    assert any("Indexed" in item.value for item in app.success)
    assert len(app.session_state["history"]) == 2
    button(app, "Reset conversation").click().run()
    assert app.session_state["history"] == []
    assert not app.exception


def test_missing_model_keeps_search_available(monkeypatch, tmp_path):
    import src.paths
    monkeypatch.setattr(src.paths, "MODEL", tmp_path / "absent.joblib")
    import src.predict
    monkeypatch.setattr(src.predict, "load_model", lambda: None)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert any("Intent prediction is unavailable" in item.value for item in app.warning)
    app.chat_input[0].set_value("What is the warranty coverage?").run()
    last = app.session_state["history"][-1]["reply"]
    assert last["intent"] is None and last["source"].document == "warranty.md"
    assert not app.exception
