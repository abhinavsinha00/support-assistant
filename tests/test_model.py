import joblib
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from src.paths import PROCESSED, REPORTS
from src.predict import load_model, predict_intent
from src.train import make_pipeline


def test_missing_model(tmp_path):
    assert load_model(tmp_path / "absent.joblib") is None
    assert predict_intent(None, "Can I return it?") is None


@pytest.mark.parametrize("kind,label", [("logistic", "Probability"), ("svc", "Decision score")])
def test_native_score_and_joblib_roundtrip(tmp_path, kind, label):
    model = make_pipeline(kind, "word1", 1)
    model.fit(["refund cash", "refund money", "card charge", "card payment", "track box", "parcel tracking"],
              ["refunds", "refunds", "payments", "payments", "order_status", "order_status"])
    path = tmp_path / "local.joblib"
    joblib.dump(model, path)
    loaded = load_model(path)
    result = predict_intent(loaded, "card payment")
    scores = (loaded.predict_proba if kind == "logistic" else loaded.decision_function)(["card payment"])[0]
    assert result == {"intent": "payments", "score_type": label, "score": pytest.approx(scores.max())}


def test_repeat_training_reproduces_published_validation_scores():
    train = pd.read_csv(PROCESSED / "train.csv")
    valid = pd.read_csv(PROCESSED / "validation.csv")
    selected = pd.read_csv(REPORTS / "model_comparison.csv").query("selected").iloc[0]
    replay = make_pipeline(selected.model, selected.features, selected.C)
    with threadpool_limits(limits=1):
        replay.fit(train.user_query, train.intent)
    original = load_model()
    score = "predict_proba" if selected.model == "logistic" else "decision_function"
    np.testing.assert_array_equal(original.predict(valid.user_query), replay.predict(valid.user_query))
    # Single-precision optimizers can stop a few rounding steps apart across processes.
    np.testing.assert_allclose(getattr(original, score)(valid.user_query),
                               getattr(replay, score)(valid.user_query), rtol=0, atol=1e-4)


def test_vectorizer_vocabulary_comes_only_from_fit():
    model = make_pipeline("logistic", "word1", 1)
    model.fit(["refund cash", "card payment"], ["refunds", "payments"])
    model.predict(["unsampledword payment"])
    assert "unsampledword" not in model["features"].vocabulary_
