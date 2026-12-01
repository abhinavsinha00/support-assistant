import pandas as pd
import pytest

from src.paths import INTENTS, PROCESSED, RAW
from src.preprocess import COLUMNS, assign_splits, clean_data, normalized


def row(number=1, question="I cannot pay", intent="payments", group="p1"):
    return [str(number), question, intent, "", group]


def frame(*rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def test_exact_and_normalized_duplicates():
    data = frame(row(), row(), row(2, " I   CANNOT pay!! ", group="alias"))
    result = clean_data(data)
    assert result.user_query.tolist() == ["I cannot pay"]


def test_duplicate_alias_joins_remaining_family_members():
    data = frame(row(), row(2, "I cannot pay!", group="alias"),
                 row(3, "Why was my card declined?", group="alias"))
    assert clean_data(data).group_id.nunique() == 1


def test_missing_values_and_optional_response():
    data = frame(row(), row(2, None), row(3, "Hello?", group=" "), row(4, "Help", intent=None))
    data.loc[0, "expected_response"] = None
    result = clean_data(data)
    assert len(result) == 1 and result.iloc[0].expected_response == ""


def test_missing_column_fails():
    with pytest.raises(ValueError, match="Missing columns"):
        clean_data(frame(row()).drop(columns="group_id"))


def test_label_conflict_detected_before_deduplication():
    with pytest.raises(ValueError, match="Conflicting"):
        clean_data(frame(row(), row(2, "i cannot pay!", "refunds")))


def test_id_cannot_identify_two_queries():
    with pytest.raises(ValueError, match="query_id"):
        clean_data(frame(row(), row(question="Where is my parcel?")))


def test_preserves_negation():
    assert normalized("I can’t pay") != normalized("I can pay")
    assert clean_data(frame(row(), row(2, "I can pay"))).shape[0] == 2


def test_close_spellings_join_families():
    text = "My card payment failed after I entered the billing address"
    data = frame(row(1, text), row(2, text.replace("entered", "enterd"), group="other"))
    assert clean_data(data).group_id.nunique() == 1


def test_reproduce_published_splits_without_overlap():
    source = pd.read_csv(RAW, keep_default_na=False, dtype=str)
    result = assign_splits(clean_data(source))
    published = pd.read_csv(PROCESSED / "cleaned.csv", keep_default_na=False, dtype=str)
    pd.testing.assert_frame_equal(result, published, check_dtype=False)
    assert result.groupby("group_id").split.nunique().max() == 1
    assert result.user_query.map(normalized).is_unique
    assert set(result.intent) == set(INTENTS)
    for split in ["train", "validation", "test"]:
        part = result[result.split == split].reset_index(drop=True)
        saved = pd.read_csv(PROCESSED / f"{split}.csv", keep_default_na=False, dtype=str)
        pd.testing.assert_frame_equal(part, saved, check_dtype=False)
