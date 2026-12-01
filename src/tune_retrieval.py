"""Select the search representation and evidence thresholds using validation only."""
import json
from itertools import product

import pandas as pd

from .paths import EVALUATION, MODELS, REPORTS, SETTINGS
from .retrieval import DocumentIndex, load_sections, supported


def main():
    valid = pd.read_csv(EVALUATION / "retrieval_validation.csv", keep_default_na=False)
    sections, _ = load_sections()
    results = []
    for features in ["word", "combined"]:
        index = DocumentIndex(sections, features)
        examples = [(row, index.rank(row.question)[0]) for row in valid.itertuples()]
        for similarity, coverage in product([0.12, 0.18, 0.24, 0.30], [0.20, 0.32, 0.44, 0.56]):
            settings = dict(similarity=similarity, coverage=coverage)
            correct, rejected = [], []
            for row, hit in examples:
                accepted = supported(row.question, hit, settings)
                section = hit["section"]
                if row.expected_document:
                    correct.append(accepted and (section.document, section.heading) ==
                                   (row.expected_document, row.expected_section))
                else:
                    rejected.append(not accepted)
            recall, specificity = sum(correct)/len(correct), sum(rejected)/len(rejected)
            results.append(dict(features=features, **settings, answerable=recall, unknown=specificity,
                                balanced=(recall + specificity)/2))
    table = pd.DataFrame(results).sort_values(["balanced", "unknown", "coverage", "similarity"],
                                               ascending=False, kind="stable")
    winner = table.iloc[0]
    settings = winner[["features", "similarity", "coverage"]].to_dict()
    MODELS.mkdir(exist_ok=True)
    SETTINGS.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    table.to_csv(REPORTS / "retrieval_tuning.csv", index=False)
    print(table.head().to_string(index=False))


if __name__ == "__main__":
    main()
