"""Compare small pipelines on validation. This command never opens the test split."""
import io
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .paths import MODEL, MODELS, PROCESSED, REPORTS, SEED

CANDIDATES = [
    ("logistic", "word1", 1.0), ("logistic", "word2", 3.0),
    ("logistic", "combined", 4.0), ("svc", "word2", 1.0),
    ("svc", "char", 1.0), ("svc", "combined", 1.0), ("svc", "combined", 2.0),
    ("svc", "focused", 2.0), ("logistic", "focused", 4.0),
]


def make_pipeline(kind, features, strength):
    filler = ["hello", "hey", "hi", "thanks", "please", "someone", "quick", "advice"]
    word = TfidfVectorizer(ngram_range=(1, 1 if features in {"word1", "focused"} else 2),
                           stop_words=filler if features == "focused" else None,
                           sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                           sublinear_tf=True, dtype=np.float32)
    if features in {"combined", "focused"}:
        vectorizer = FeatureUnion([("word", word), ("char", char)])
    else:
        vectorizer = char if features == "char" else word
    classifier = (LinearSVC(C=strength, random_state=SEED, dual=True) if kind == "svc"
                  else LogisticRegression(C=strength, max_iter=300, random_state=SEED))
    return Pipeline([("features", vectorizer), ("classifier", classifier)])


def metrics(labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(labels, predictions), macro_precision=precision,
                macro_recall=recall, macro_f1=f1)


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    valid = pd.read_csv(PROCESSED / "validation.csv")
    MODELS.mkdir(exist_ok=True)
    results = []
    best_key = None
    with threadpool_limits(limits=1):
        for kind, features, strength in CANDIDATES:
            model = make_pipeline(kind, features, strength)
            start = time.perf_counter()
            model.fit(train.user_query, train.intent)
            train_seconds = time.perf_counter() - start
            pred = model.predict(valid.user_query)
            row = metrics(valid.intent, pred)
            buffer = io.BytesIO()
            joblib.dump(model, buffer, compress=3)
            size = buffer.tell()
            start = time.perf_counter()
            for query in valid.user_query.iloc[:40]:
                model.predict([query])
            ms = 1000 * (time.perf_counter() - start) / min(40, len(valid))
            row.update(model=kind, features=features, C=strength, train_s=train_seconds,
                       warm_ms=ms, model_bytes=size)
            # Prefer validation F1, then smaller artifact. No test-set tie breaker.
            key = (row["macro_f1"], -size)
            if best_key is None or key > best_key:
                best_key, best_row, best_model = key, row, buffer.getvalue()
            results.append(row)
    for row in results:
        row["selected"] = row is best_row
    temp = MODEL.with_suffix(".tmp")
    temp.write_bytes(best_model)
    temp.replace(MODEL)
    pd.DataFrame(results).to_csv(REPORTS / "model_comparison.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
