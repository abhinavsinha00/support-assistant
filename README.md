# CPU-Friendly Intelligent Customer Support Assistant

Northline is a fictional shop. This Streamlit app helps a customer find a documented policy and helps a support team classify the question. Ask “How can I download a receipt?” to see the billing intent, the model's probability and the exact passage that answers the question. Ask “Who designed your logo?” to see the no-answer path.

![A local chat answer with the original receipt policy expanded](reports/screenshots/03_source.png)

## Run on Windows

The verified Windows environment uses 64-bit Python 3.14.6. The direct pins require at least Python 3.11. The installed SciPy 1.18.0 dependency requires Python 3.12 or newer, so a Python 3.11 installation would need a different compatible dependency resolution. Only Python 3.14.6 was exercised in this audit. Extract the ZIP before running commands. In VS Code, open the folder containing `app.py` and run the following in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the localhost address printed by Streamlit, normally `http://127.0.0.1:8501`. Press Ctrl+C in the terminal to stop the server. Calling the venv's Python explicitly works even when PowerShell script activation is disabled. To use the shorter commands below, activate that same environment or choose it as the VS Code Python interpreter and open a new terminal.

```powershell
.\.venv\Scripts\Activate.ps1
```

Initial dependency installation needs internet or a local wheel collection. The data, trained pipeline, search settings and documents ship in this folder. All runtime operations use local files. Streamlit listens on loopback and usage statistics are disabled. Only load joblib artifacts that you created or whose origin you trust. Rebuild this copy from the CSV if its provenance is uncertain.

## How the application works

1. The classifier transforms the question with its fitted TF-IDF pipeline. The interface shows the winning intent and its native probability for Logistic Regression or decision score for LinearSVC.
2. Independently, the retriever ranks every document section. It weighs headings, uses word unigrams and bigrams, and takes cosine similarity on normalized sparse vectors. A small shared vocabulary handles common terms such as “parcel” and “package.”
3. The best section must meet both similarity and term-coverage thresholds. Coverage is the fraction of distinct, normalized content terms in the question also found in the candidate. Extra checks look for requested quantities and policy details. On acceptance the answer is the original passage, with its filename and heading. On refusal the app displays “I could not find that information in the provided documents.”
4. Expand **Read source section** to verify the passage or **Inspect top 3 matches** to compare candidates. Search continues to work if the intent model is missing.
5. **Rebuild document index** reloads the local library. A filename, size or modification-time change also invalidates the cached index on the next interaction. **Reset conversation** clears this session's history. Each message preserves the source text shown when it was answered.

## Project layout

```text
app.py                        Streamlit entry point
.streamlit/config.toml        Local server and visual settings
data/raw/support_queries.csv  Original synthetic questions and family IDs
data/processed/               Cleaned CSV and three labeled splits
data/evaluation/              Separate retrieval validation and final questions
documents/                    12 fictional Northline policies, 25 sections
models/                       intent.joblib and retrieval.json
src/                          paths, preprocess, train, predict, retrieval,
                              tune_retrieval, assistant and evaluate
tests/                        Data, classifier, search and Streamlit tests
reports/                      Results, phase log, figures, screenshots, PDF, video
requirements.txt              Tested direct package versions
demo_script.md                Timed walkthrough and viva prompts
```

## Data and leakage prevention

A synthetic corpus was developed specifically for this project. No customer records, names, personal addresses, or external datasets were used. It contains 240 scenario families across six intents. Each family includes three differently phrased questions and two conversational variations with different openings or endings. Some variations also include changes in letter case or spelling. The resulting 1,200 rows represent 240 independent grouping units. Labels represent the customer's actual intent, including cases where the library does not contain a relevant policy. For example, a refused payment is classified as a billing issue, while a frozen payment page is classified as technical support.

The dataset uses five fields: `query_id`, `user_query`, `intent`, `expected_response` and `group_id`. Only 30 rows contain approved responses, which are excluded from text features. Data cleaning removes incomplete rows, normalizes duplicate queries and flags conflicting labels or IDs. Similar groups are identified using a 0.88 cosine similarity threshold. Since this method may miss semantic similarities, manually assigned group IDs remain the main protection against data leakage.

| Intent | Train | Validation | Test |
|---|---:|---:|---:|
| Order status | 140 | 30 | 30 |
| Refunds | 140 | 30 | 30 |
| Payments | 140 | 30 | 30 |
| Product information | 140 | 30 | 30 |
| Account support | 140 | 30 | 30 |
| Technical support | 140 | 30 | 30 |
| **Total** | **840** | **180** | **180** |

All 1,200 rows survived cleaning. Final normalized duplicates and overlapping groups both equal zero. A seeded within-intent shuffle keeps each family together. Train, validation and test have 168, 36 and 36 families. Only training queries fit the classifier vocabulary and IDF. Search fits its own index on the local policy library. Raw data, a quality summary and split counts are included for inspection.

## Reproduce the experiments

From the project root, in the project environment, run these commands in order. They regenerate the named outputs in place. To preserve your original submission, use a second extracted copy.

```powershell
python -m src.preprocess
python -m src.train
python -m src.tune_retrieval
python -m src.evaluate
python -m pytest -q
python -m streamlit run app.py
```

Preprocessing writes `data/processed/`. Training compares nine small configurations using validation only and saves the winning model. Search tuning uses 22 answerable and 12 unknown validation questions and writes `models/retrieval.json`. Evaluation consumes both frozen configurations and writes `reports/`. Run `src.evaluate` after settling on a configuration. Use validation data for development and collect new held-out data for subsequent comparisons.

## Model comparison

Unigram means one word at a time. Word pairs add adjacent two-word features. Combined uses word unigrams/bigrams plus character n-grams of length 3–5 within word boundaries. Focused uses word unigrams with eight conversational fillers removed plus the same character features. Regularization strength is controlled by C. The classes are balanced, so all candidates use equal example weights. All runs are single-process CPU fits, with native numerical thread pools limited to one.

| Classifier | Features | C | Validation accuracy | Validation macro F1 |
|---|---|---:|---:|---:|
| Logistic Regression | Unigrams | 1 | 86.67% | 0.8646 |
| Logistic Regression | Word pairs + unigrams | 3 | 86.11% | 0.8607 |
| Logistic Regression | Combined | 4 | 90.00% | 0.8981 |
| LinearSVC | Word pairs + unigrams | 1 | 86.11% | 0.8607 |
| LinearSVC | Character | 1 | 89.44% | 0.8927 |
| LinearSVC | Combined | 1 | 90.00% | 0.8977 |
| LinearSVC | Combined | 2 | 90.00% | 0.8983 |
| LinearSVC | Focused | 2 | 89.44% | 0.8909 |
| **Logistic Regression** | **Focused** | **4** | **90.56%** | **0.9022** |

Selection maximizes validation macro F1 with serialized size as an exact-tie breaker. The winner fit in 0.543 s, averaged 3.52 ms for single-question classification across 40 validation queries, and occupies 165,013 bytes (161.1 KiB). The strongest SVM occupies 371,947 bytes. See `reports/model_comparison.csv` for all fits, timings and sizes.

**Final intent test.** The selected model correctly classified 156/180 rows. Accuracy was 86.67%, macro precision 0.8729, macro recall 0.8667 and macro F1 0.8666. Payments had the lowest recall, 22/30. Inspect `reports/test_predictions.csv` for all 180 questions, expected and predicted labels, and native scores. The classification report, confusion matrix CSV and matrix figure are alongside it. Each test family contributes five correlated measurements. Scores on new customer language may differ substantially.

## Retrieval and latency

The validation sweep compares word-only and combined word/character indexes at four similarity and four coverage cutoffs each. The objective equally weights correct cited answers on answerable questions and correct refusals on unknowns. Ties favor more correct refusals, then stricter coverage and similarity; the smaller word index wins identical configurations across feature types. The winner uses word features, minimum cosine **0.18** and minimum coverage **0.44**. On validation, 20/22 answerable questions received the right section and 10/12 unknowns were declined.

| Frozen final check | Result | Denominator |
|---|---:|---|
| First-ranked gold section | 14/15 (93.33%) | Answerable questions |
| Gold section in first three | 15/15 (100%) | Answerable questions |
| Correct cited answer delivered | 12/15 (80%) | Answerable questions |
| Citation matches gold and answer equals passage | 12/12 (100%) | All issued citations |
| Correctly declined unknown | 5/5 (100%) | Unknown questions |
| Correct answer-versus-decline decision | 17/20 (85%) | All questions |
| Correct answer or correct refusal | 17/20 (85%) | All questions |

The nearest section is logged even for a refusal; the cited section is blank in those rows. Every question, expected result, top-three section IDs, score, answer, citation decision and wall time is in `reports/retrieval_results.csv`. These denominators distinguish finding a passage from choosing to show it.

The benchmark used Windows 11, a Core i5-12500H, 16 logical CPUs and Python 3.14.6. After imports, the first model load took **66.99 ms**, and reading/indexing documents took **55.74 ms**. These measurements start with empty application-level caches. OS file caches were uncontrolled. After one warm-up, 20 sequential single-question calls to the complete assistant took **3.43 ms mean, 3.17 ms median and 5.91 ms maximum**. The interval includes intent prediction, search and answer assembly. It excludes browser rendering, process startup and test scoring. See `reports/metrics.json` for unrounded values. The machine had 15.7 GiB physical RAM. A separate replay sampled process memory in `reports/reproducibility.json`; no physical 4 GB laptop was tested.

## What failed and how to improve it

| Observed behavior | Next experiment |
|---|---|
| “Is my replacement on its way?” was labeled product information. | Add independently worded replacement-shipping families to training. |
| “Can I swap this purchase for another size?” was labeled product information. | Add size questions with exchange and pre-purchase meanings. |
| “My bank app shows duplicate authorisations” was labeled technical support. | Add billing examples that mention apps, alongside genuine app failures. |
| A post-inspection refund question ranked Return label above Refund timing. | Try passage-level synonyms for credits and bank posting; validate on fresh questions. |
| After dispatch and Contact hours ranked first for two questions but failed coverage (0.25 and 0.40). | Compare stemming and better weighting of informative terms using new validation data. |
| Only five unknowns exercised final refusal behavior. Text overlap alone cannot establish that a section answers every qualifier. | Add independently written near-misses, multi-part questions and unsupported locations; review false accepts manually. |

The model's probability estimates intent; it cannot certify an answer or verify account information. Session history is for display. Each new question stands on its own. The sample policies describe a fictional business and would need review before any real deployment.

## Tests, report and walkthrough

The supplied run of `python -m pytest -q` passed **26 tests**, with zero failures. The tests include a repeat fit on validation, verification of split membership, invalid-file handling, model-free retrieval and Streamlit chat actions. The local browser run also exercised both history controls with external HTTP requests blocked. The recorded demonstration uses synthetic narration and real local app and command output.

- [Four-page project report](reports/project_report.pdf)
- [Narrated demo](reports/demo.mp4) and [demo script](demo_script.md)
- [Phase log and acceptance audit](reports/phase_log.md)
- [Recorded test output](reports/tests.txt)
- [Final quality audit, execution evidence and limitations](reports/quality_audit.md)
- [15-minute walkthrough preparation](walkthrough_guide.md)

To repeat the audit's separate data experiment, run `python -m src.compare_fresh`. It fits a candidate using the original training split and 36 new questions, compares both models on 36 fresh validation questions and saves the row-level results to `reports/fresh_validation_predictions.csv`. It never reads the original test split or writes a model. Both systems got 35/36 correct in this experiment.

Before your viva, trace an unfamiliar example through preprocessing, classification and retrieval. Explain why the model can classify a question whose answer is absent, and reproduce one of the reported failures in your own words.
