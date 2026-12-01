"""Clean the raw CSV and assign whole question families to splits."""
import json
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from .paths import INTENTS, PROCESSED, RAW, REPORTS, SEED

COLUMNS = ["query_id", "user_query", "intent", "expected_response", "group_id"]


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return " ".join(re.findall(r"\w+(?:'\w+)*", text))


def link_similar_groups(frame):
    """Join families connected by very similar strings, even across different IDs."""
    parents = {g: g for g in frame.group_id}

    def root(group):
        while group != parents[group]:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    # Hashing has no fitted vocabulary. The classifier never sees this matrix.
    vectorizer = HashingVectorizer(analyzer="char", ngram_range=(3, 5),
                                   n_features=2**18, alternate_sign=False)
    matrix = vectorizer.transform(frame["_key"])
    groups = frame.group_id.tolist()
    for start in range(0, len(groups), 128):
        scores = (matrix[start:start + 128] @ matrix.T).tocoo()
        for row, col in zip(scores.row[scores.data >= 0.88], scores.col[scores.data >= 0.88]):
            left, right = root(groups[start + row]), root(groups[col])
            if left != right:
                parents[max(left, right)] = min(left, right)
    return frame.group_id.map(lambda group: root(group))


def clean_data(raw):
    missing = sorted(set(COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    frame = raw[COLUMNS].fillna("").astype(str).copy()
    for column in COLUMNS:
        frame[column] = frame[column].str.strip()
    frame["user_query"] = frame.user_query.str.split().str.join(" ")
    frame["_key"] = frame.user_query.map(normalized)
    required = ["query_id", "_key", "intent", "group_id"]
    frame = frame.loc[frame[required].ne("").all(axis=1)].copy()
    if frame.empty:
        raise ValueError("No usable queries")
    if not frame.intent.isin(INTENTS).all():
        raise ValueError("Unknown intent in dataset")
    if frame.groupby("_key").intent.nunique().gt(1).any():
        raise ValueError("Conflicting intent labels for the same normalized query")
    if frame.groupby("query_id")["_key"].nunique().gt(1).any():
        raise ValueError("A query_id refers to different questions")
    frame["group_id"] = link_similar_groups(frame)
    return frame.drop_duplicates("_key").drop(columns="_key").reset_index(drop=True)


def assign_splits(frame, seed=SEED):
    """Stratify families by their most frequent intent, then shuffle within each intent."""
    rng = np.random.default_rng(seed)
    family_labels = pd.crosstab(frame.group_id, frame.intent).idxmax(axis=1)
    assignments = {}
    for _, families in family_labels.groupby(family_labels):
        groups = rng.permutation(sorted(families.index))
        if len(groups) < 3:
            raise ValueError("Each intent needs at least three independent families")
        held = max(1, round(0.15 * len(groups)))
        for name, subset in [("validation", groups[:held]), ("test", groups[held:2 * held]),
                             ("train", groups[2 * held:])]:
            assignments.update(dict.fromkeys(subset, name))
    split = frame.assign(split=frame.group_id.map(assignments))
    if split.groupby("group_id").split.nunique().max() != 1:
        raise RuntimeError("A family was assigned to more than one split")
    return split


def main():
    raw = pd.read_csv(RAW, keep_default_na=False)
    clean = clean_data(raw)
    frame = assign_splits(clean)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(PROCESSED / "cleaned.csv", index=False)
    for name, part in frame.groupby("split"):
        part.to_csv(PROCESSED / f"{name}.csv", index=False)
    counts = pd.crosstab(frame.intent, frame.split, margins=True)
    counts.to_csv(REPORTS / "split_counts.csv")
    quality = dict(raw_rows=len(raw), usable_rows=len(frame), removed=len(raw)-len(frame),
                   groups=int(frame.group_id.nunique()), blank_responses=int(frame.expected_response.eq("").sum()),
                   normalized_duplicates=int(frame.user_query.map(normalized).duplicated().sum()),
                   overlapping_groups=int(frame.groupby("group_id").split.nunique().gt(1).sum()))
    (REPORTS / "data_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print(counts.to_string(), quality, sep="\n")


if __name__ == "__main__":
    main()
