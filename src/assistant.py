from .predict import predict_intent
from .retrieval import NO_ANSWER, supported


def answer_question(question, model, index, settings):
    question = question.strip()
    if not question:
        raise ValueError("Enter a support question.")
    intent = predict_intent(model, question)
    hits = index.rank(question)
    first = hits[0]
    source = first["section"] if supported(question, first, settings) else None
    return {"intent": intent, "answer": source.text if source else NO_ANSWER,
            "source": source, "hits": hits}
