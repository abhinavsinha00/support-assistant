"""Run the frozen model and search configuration on both final sets."""
import json
import os
import platform
import statistics
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from threadpoolctl import threadpool_limits

from .assistant import answer_question
from .paths import EVALUATION, INTENTS, MODEL, PROCESSED, REPORTS
from .predict import load_model, predict_intent
from .retrieval import DocumentIndex, load_sections, read_settings
from .train import metrics


def cpu_name():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def save_figures(test, predictions):
    folder = REPORTS / "figures"
    folder.mkdir(exist_ok=True)
    labels = [name.replace("_", "\n") for name in INTENTS]
    fig, ax = plt.subplots(figsize=(7, 5))
    matrix = confusion_matrix(test.intent, predictions, labels=INTENTS)
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.tick_params(labelsize=8)
    ax.set_title(f"Intent predictions on {len(test)} held-out queries")
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    counts = pd.read_csv(REPORTS / "split_counts.csv", index_col=0).drop(index="All")
    ax = counts[["train", "validation", "test"]].plot.barh(
        stacked=True, color=["#1c5164", "#419e96", "#e5af56"], figsize=(7, 3.2))
    ax.set(xlabel="Queries", ylabel="", title="Query families stay together across splits")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)
    ax.figure.tight_layout()
    ax.figure.savefig(folder / "dataset_splits.png", dpi=150)
    plt.close(ax.figure)


def run():
    test = pd.read_csv(PROCESSED / "test.csv", keep_default_na=False)
    final = pd.read_csv(EVALUATION / "retrieval_final.csv", keep_default_na=False)
    start = perf_counter()
    model = load_model()
    model_ms = 1000 * (perf_counter() - start)
    if model is None:
        raise FileNotFoundError("Train the classifier with python -m src.train first.")
    start = perf_counter()
    settings = read_settings()
    sections, warnings = load_sections()
    if warnings:
        raise ValueError(warnings)
    index = DocumentIndex(sections, settings["features"])
    index_ms = 1000 * (perf_counter() - start)

    predictions = pd.DataFrame([predict_intent(model, q) for q in test.user_query])
    predicted = predictions.intent
    test.assign(predicted=predicted, score_type=predictions.score_type, score=predictions.score).to_csv(
        REPORTS / "test_predictions.csv", index=False)
    scores = metrics(test.intent, predicted)
    breakdown = classification_report(test.intent, predicted, labels=INTENTS, output_dict=True, zero_division=0)
    (REPORTS / "classification_report.json").write_text(json.dumps(breakdown, indent=2), encoding="utf-8")
    pd.DataFrame(confusion_matrix(test.intent, predicted, labels=INTENTS), index=INTENTS,
                 columns=INTENTS).to_csv(REPORTS / "confusion_matrix.csv")

    answer_question("Where is the receipt?", model, index, settings)
    rows = []
    for row in final.itertuples(index=False):
        start = perf_counter()
        result = answer_question(row.question, model, index, settings)
        latency = 1000 * (perf_counter() - start)
        hits, source = result["hits"], result["source"]
        top = hits[0]["section"]
        gold = (row.expected_document, row.expected_section)
        matches = [(h["section"].document, h["section"].heading) == gold for h in hits]
        cited = source is not None
        correct_citation = cited and matches[0] and result["answer"] == source.text
        rows.append(dict(question=row.question, expected_document=gold[0], expected_section=gold[1],
                         retrieved_document=top.document, retrieved_section=top.heading,
                         similarity=hits[0]["similarity"], coverage=hits[0]["coverage"],
                         top3_sections=" | ".join(h["section"].section_id for h in hits),
                         top1_match=matches[0], top3_match=any(matches), answer=result["answer"],
                         cited_document=source.document if cited else "", cited_section=source.heading if cited else "",
                         retrieval_success=correct_citation if gold[0] else not cited,
                         citation_correct=correct_citation if cited else None,
                         no_answer_correct=(not cited) == (not gold[0]), latency_ms=latency))
    records = pd.DataFrame(rows)
    records.to_csv(REPORTS / "retrieval_results.csv", index=False)
    answerable = records[records.expected_document != ""]
    unknown = records[records.expected_document == ""]
    citations = records.citation_correct.dropna()
    retrieval = dict(questions=len(records), answerable=len(answerable), unknown=len(unknown),
                     top1=float(answerable.top1_match.mean()), top3=float(answerable.top3_match.mean()),
                     grounded_success=float(answerable.retrieval_success.mean()),
                     citations_issued=len(citations), citations_correct=int(citations.sum()),
                     citation_accuracy=float(citations.mean()) if len(citations) else None,
                     unknown_rejection=float(unknown.no_answer_correct.mean()),
                     answerability_accuracy=float(records.no_answer_correct.mean()),
                     overall_success=float(records.retrieval_success.mean()))
    system = dict(cpu=cpu_name(), logical_cpus=os.cpu_count(), os=platform.platform(),
                  python=platform.python_version(), numerical_threads=1)
    timing = dict(model_load_ms=model_ms, document_index_ms=index_ms, warm_queries=len(rows),
                  mean_ms=records.latency_ms.mean(), median_ms=statistics.median(records.latency_ms),
                  max_ms=records.latency_ms.max())
    summary = dict(test_rows=len(test), classification=scores, model_bytes=MODEL.stat().st_size,
                   retrieval=retrieval, timing=timing, environment=system)
    (REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_figures(test, predicted)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
