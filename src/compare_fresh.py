"""One data-only comparison on new validation questions. Run with python -m src.compare_fresh."""
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from .paths import PROCESSED, ROOT
from .predict import load_model
from .train import metrics


def main():
    original = pd.read_csv(PROCESSED / "train.csv")
    fresh = pd.read_csv(ROOT / "data/experiments/fresh_intents.csv")
    addition = fresh[fresh.split == "train"]
    validation = fresh[fresh.split == "validation"].copy()
    if set(addition.group_id) & set(validation.group_id):
        raise ValueError("Fresh training and validation share a family")
    train = pd.concat([original, addition], ignore_index=True)
    baseline = load_model()
    candidate = clone(baseline)
    with threadpool_limits(limits=1):
        candidate.fit(train.user_query, train.intent)
        for name, model in [("baseline", baseline), ("augmented", candidate)]:
            validation[name] = model.predict(validation.user_query)
            scores = metrics(validation.intent, validation[name])
            payment_rows = validation[validation.intent == "payments"]
            correct = int(payment_rows[name].eq("payments").sum())
            print(f"{name}: macro F1 {scores['macro_f1']:.4f}, "
                  f"accuracy {scores['accuracy']:.4f}, payments {correct}/{len(payment_rows)}")
    validation.to_csv(ROOT / "reports/fresh_validation_predictions.csv", index=False)


if __name__ == "__main__":
    main()
