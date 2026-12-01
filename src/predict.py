"""Load the project's trusted local pipeline and expose its native score."""
import joblib

from .paths import MODEL


def load_model(path=MODEL):
    if not path.is_file():
        return None
    return joblib.load(path)


def predict_intent(model, question):
    if not question.strip():
        raise ValueError("Enter a support question.")
    if model is None:
        return None
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba([question])[0]
        label = "Probability"
    else:
        scores = model.decision_function([question])[0]
        label = "Decision score"
    best = scores.argmax()
    return {"intent": str(model.classes_[best]), "score": float(scores[best]), "score_type": label}
