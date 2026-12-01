# Development log and acceptance audit

Each phase lists the artifact, execution evidence and an independent review step. Timings describe this machine. The assignment uses a 14-day schedule and leaves the supervisor's deadline blank.

## 1. Read the assignment and inspect the workspace

Read all four pages of the supplied CPU-only internship PDF with pypdf. Inspected the workspace with `Get-ChildItem -Force` and `rg --files --hidden`. The workspace contained empty output and scratch directories. The installed Python, classical ML libraries, Streamlit, pytest, Poppler and a local browser were available. No project files needed migration. Verify the assignment's submission section, which includes a ZIP or repository, report and recorded demo.

## 2. Map requirements to deliverables

| Assignment | Implementation | Verify |
|---|---|---|
| A · data and splits | Raw CSV, cleaner, family split, cleaned data, quality summary and plots | Check the 1,200 rows, six labels and group membership. |
| B · classical ML | Two model families, nine configurations, native scores and saved pipeline | Compare validation rows, then inspect the frozen test predictions. |
| C · local search | Twelve policy files, section IDs, sparse index, separate validation and final questions | Trace one accepted question and one refusal. |
| D · app | Local Streamlit chat, history, citations, source views, cache and controls | Use examples, reset, edit a local document and rebuild. |
| E · tests and reporting | Four test modules, per-question timing, matrix, failure cases and PDF | Repeat pytest and compare the report with the CSVs. |
| Submission | Source tree, trained model, PDF, video, script and ZIP | Open the archive, play the demo and reproduce in a second copy. |

The plan uses fictional data and policies, local extraction and zero paid services. No extra process or account is required for inference. This mapping was a document review and involved no training command.

## 3. Build and split the dataset

Created `data/raw/support_queries.csv`, `src/preprocess.py`, `src/paths.py`, the processed split files, `data_quality.json` and `split_counts.csv`. Ran `python -m src.preprocess`. All 1,200 rows survived. There are 240 groups, six balanced classes, zero normalized duplicates and zero overlapping groups. A normalized duplicate with competing labels raises an error before any row is discarded. There are 1,170 optional blank responses. Inspect a five-row family and confirm all of its rows share the split. The known limitation is limited independent linguistic variety despite the row count.

## 4. Compare classifiers on validation

Created `src/train.py`, `src/predict.py`, `models/intent.joblib` and `model_comparison.csv`. Ran `python -m src.train`. Seven initial candidates exposed confusions involving tracking-page errors and product terms. Two further validation-only candidates used word unigrams, eight filler stop words and character features. Logistic Regression with C = 4 won at 0.9022 macro F1; best LinearSVC reached 0.8983. The winner used 165,013 bytes. The training command never reads test.csv. Check the selected row and compare a prediction with the native classifier probability. Equal class sizes made class weighting unnecessary.

## 5. Build and validate retrieval

Created `documents/`, `data/evaluation/`, `src/retrieval.py`, `src/tune_retrieval.py`, `src/assistant.py`, `models/retrieval.json` and `retrieval_tuning.csv`. Authored and fixed the 20 final questions before tuning. Ran `python -m src.tune_retrieval`. The initial validation search confused return and billing passages and could accept a topic match for an unavailable detail. Added domain word normalization and checks for requested attributes, quantities and unique records, then reran validation. The chosen word index, cosine 0.18 and coverage 0.44, produced 20/22 appropriate answers and 10/12 appropriate refusals. The classifier never filters the document library. Inspect a passage and its numeric section ID in the UI.

## 6. Implement the local application

Created `app.py` and `.streamlit/config.toml`. Launched `python -m streamlit run app.py --server.port 8764` for verification. A network sandbox initially blocked loopback, then permitted local communication. Chrome exercised the app with external HTTP requests blocked. The session retained two messages and their replies, opened the source and ranked candidates, rebuilt 25 sections and reset the conversation. The full screenshots are in `screenshots/`. Repeat with the README launch command; its default port is 8501.

## 7. Run and repair the tests

Created `tests/test_data.py`, `test_model.py`, `test_search.py` and `test_app.py`. First run of `python -m pytest -q` returned 24 passes and two failures. CSV round-tripping changed pandas' in-memory string dtype. A repeat fit differed in predicted probability by up to 0.00001282. The corrected checks require matching values and group membership, identical predicted labels, and native scores within 0.0001 absolute tolerance. The complete suite then passed 26 tests with zero failures. See `tests.txt` for the captured output. Read the assertions before running the same command yourself.

## 8. Measure the frozen system and inspect failures

Ran `python -m src.evaluate` once after validation choices were frozen. It generated `metrics.json`, `classification_report.json`, `confusion_matrix.csv`, `test_predictions.csv`, `retrieval_results.csv` and both figures. Test accuracy was 156/180 and macro F1 was 0.8666. Search ranked the correct section in its top three for 15/15, delivered 12 correct cited answers and declined 5/5 unknowns. Three answerable questions were declined. Mean warm assistant time was 3.43 ms across 20 queries. The README and report discuss specific error rows and changes to test on future data. Independently count refusals before interpreting the 100% citation statistic.

A separate empty project copy received the source, original raw CSV, documents and retrieval question files. Reran preprocessing, training and retrieval tuning there. All four processed CSVs, all nine classification validation outcomes and the retrieval settings reproduced. Sampled peak process memory was 177.72 MiB for preprocessing, 198.71 MiB for training and 165.47 MiB for tuning. Sampling was every 40 ms using the process working set, so very short peaks can be missed. This replay used installed dependencies whose direct versions matched requirements.txt. A clean internet package installation and a physical 4 GB system remain untested.

## 9. Document and record the project

Created the README, timed demo script, four-page PDF, actual app screenshots and a narrated local screen recording. Rendered all four PDF pages with Poppler and inspected the figures, diagram and cropped screenshots. The recording loads the artifact, classifies a query, displays a cited answer, refuses an unknown, runs pytest and demonstrates the sidebar actions. The synthetic narration supports review; the student can repeat the walkthrough in their own words. Compare the report's rounded metrics with `metrics.json` and inspect the full screenshots for UI details.

## 10. Audit the submission

| Acceptance condition | Evidence and boundary |
|---|---|
| Laptop CPU and zero paid services | Sparse CPU pipelines, single-worker fitting, loopback app and working local browser flow. Smaller hardware was not directly benchmarked. |
| Two classical models honestly compared | Validation comparison, selected pipeline, untouched held-out evaluation and all 180 predictions included. The 0.90 test target was missed. |
| Relevant local section with citation | 14/15 correct at rank one; all 12 displayed citations matched the gold section and the returned text. |
| Unknown questions | Five out of five final unknowns declined with the required sentence. Answerable coverage was 12/15. |
| Local app and reset | Browser and AppTest exercised chat, citation, history, rebuild and reset. Missing-model search covered by test. |
| Reproducibility | Windows setup, version pins, seed, raw data, deterministic family splits, native-score test and clean-copy replay. |
| Tests and report | 26 passing tests, four-page report with actual screenshots, confusion matrix, measured CPU latency and failure analysis. |
| Submission | Project ZIP includes data, source, trusted local model, tests, documentation, report and a 5–8 minute MP4. Temporary build files and caches are excluded. |

The archive is for local submission and review. No external repository, video host or account was used.
