# Final quality audit

**Release decision.** Keep the shipped intent model and retrieval settings. All 26 existing tests passed in 15.71 seconds in the audit copy. Recomputed metrics matched the saved evaluation files. The one missing submission file in the working folder was the demo video. It was recovered byte-for-byte from the original submission ZIP. The other 59 original archive entries matched the starting folder. The refreshed package includes the updated report, a spoken demo script, a 15-minute guide and the fresh-data comparison.

## Assignment compliance

| Requirement in the four-page assignment | Evidence from this audit | Status |
|---|---|---|
| Local CPU assistant and budget | Scikit-learn sparse features and linear estimators. Search uses a local TF-IDF index, cosine similarity and a 25-element dense score vector. Setup uses local files and the app binds to loopback. | CPU path exercised. No hosted inference dependency. |
| Dataset, schema, cleaning and split | Synthetic CSV with the required columns plus group ID. Cleaning and all four processed CSVs reproduced from the raw file. Duplicate, label conflict, missing field, optional response and group checks passed. | Verified |
| 2–3 dataset plots or summary tables | The split figure in `figures/dataset_splits.png`, counts by intent and split in `split_counts.csv`, and the independent data-quality table below. The confusion matrix is an additional model figure. | Verified |
| Two classical models and a fair choice | Refit all nine candidates in a scratch copy. Every validation accuracy, precision, recall and F1 matched. Best validation macro F1 was 0.9022 for Logistic Regression and 0.8983 for LinearSVC. Selection code fits the pipeline on training queries only. | Verified |
| Classification outputs | Matched all 180 row IDs, texts and gold labels to test.csv, then matched their predictions and probability scores to the saved pipeline. All class and macro report entries and all 36 confusion-matrix cells agreed. | Verified; exceeds 10 examples |
| Document search and citations | Loaded 12 documents and 25 sections. Recomputed ranking and both threshold inputs for all 20 final questions. Confirmed all top-three IDs, answers, citation flags, refusal text and match flags against actual passages and independent gold columns. | Verified |
| Validation and unknowns | Retrieval sweep reproduced all 32 validation outcomes. Best settings were word features, cosine 0.18 and coverage 0.44. Original validation had 22 answerable and 12 unknown questions. Final had 15 and 5. No normalized question was shared by these two sets. | Verified |
| Local interface | AppTest ran chat, examples, history, evidence views via the reply object, model-missing fallback, index rebuilding and reset. Examined the original browser screenshots and decoded the demo. The recorded browser run shows the expanded source and ranked matches. | App behavior retested. Browser visuals are recorded evidence from the original run. |
| Timing for 20 queries and CPU feasibility | Recalculated all three published warm timing statistics from 20 row timings. Independently sampled replay memory and timed 20 validation queries. See the measurement details below. | Verified on available CPU |
| Tests, reproducibility and installation | Ran the original `python -m pytest -q`. All 26 passed. Raw-input replay reproduced splits, validation outcomes and settings. Installed direct package versions match requirements.txt. | Verified on Python 3.14.6. Other interpreters and clean installation remain unverified. |
| Report, analysis and video | Rendered and inspected four PDF pages. Report now includes an explicit nine-row comparison, confusion matrix, real screenshots, three billing failure patterns and three retrieval failures with proposals. Decoded the full 350.426-second H.264/AAC MP4 and checked frames showing model load, grounded reply, refusal, tests and reset. | Verified |
| Submission and walkthrough | ZIP includes code, CSVs, policy files, trained model, tests, requirements, README, report, MP4 and timed scripts. Excludes generated caches and virtual environments. A file inventory maps the original submission entries to assignment tasks. | Verified locally. No upload was requested. |

The PDF lists a 14-day schedule and leaves the supervisor’s deadline blank. The audit can verify local artifacts and executions. The reviewer assesses the student’s independent understanding during the walkthrough.

## Data quality and leakage

| Check | Observed |
|---|---:|
| Raw rows / cleaned rows | 1,200 / 1,200 |
| Classes / rows per class | 6 / 200 |
| Families / rows per family | 240 / 5 |
| Train / validation / test rows | 840 / 180 / 180 |
| Train / validation / test families | 168 / 36 / 36 |
| Blank optional expected responses | 1,170 |
| Normalized duplicates / overlapping group IDs | 0 / 0 |
| Maximum cross-family-split shingle cosine | 0.6715, below the merge threshold of 0.88 |

The repeat split matched byte-for-byte. The maximum character-shingle cosine was 0.5911 across train/test, 0.6715 across train/validation and 0.5724 across validation/test. This checks the project's lexical rule. Semantic overlap between independently worded questions remains possible. Five examples from one family are correlated. In particular, the eight missed payment rows represent only three situations. The training input is `user_query` alone. Group IDs, response hints and intent labels never enter the vectorizer.

## Metrics and their denominators

| Check | Recomputed result | Source |
|---|---:|---|
| Test accuracy | 156/180 = 86.67% | test_predictions.csv |
| Macro precision / recall / F1 | 0.8729 / 0.8667 / 0.8666 | classification_report.json and predictions |
| Correct first section / correct in first three | 14/15 / 15/15 | retrieval_results.csv, answerable rows |
| Correct cited answer delivered | 12/15 = 80% | answerable rows |
| Issued citations matching section and original text | 12/12 = 100% | all accepted rows and policy texts |
| Correct refusal on unknowns | 5/5 | deliberately unanswerable rows |
| Correct answer-or-decline decision / correct overall result | 17/20 / 17/20 | all final questions |
| Winning model size | 165,013 bytes (161.1 KiB) | joblib file on disk |
| Original warm CPU mean / median / max | 3.43 / 3.17 / 5.91 ms | 20 per-question latencies |

The source sections substantiate all 12 accepted answers. A shipping comparison returns the standard and express time ranges; it gives the reader enough evidence to compare them without promising an exact arrival date. The final test accuracy and F1 both fell below the requested 0.90 engineering targets. The PDF specifies no required minimum classification score.

The original load and index times (66.99 and 55.74 ms), and each candidate's original fit time, validation inference time and compressed size, agree with the recorded metrics files. Historical wall-clock observations cannot be independently recreated exactly. A separate process in this audit measured 51.03 ms to load the model and 35.77 ms to load and index documents after imports. On the first 20 retrieval validation questions, after one warm-up with one numerical thread, the complete assistant took 6.82 ms mean, 6.59 ms median and 11.51 ms maximum. This is a different query set and timing run. Both benchmarks exclude browser rendering.

## Why the payment model missed eight rows

Payment precision was 22/24 = 91.67%, recall 22/30 = 73.33% and F1 0.8148. The two false-positive payments were actually technical support. The eight missed payment questions were distributed as follows.

| Family and evidence | What happened | Practical next experiment |
|---|---|---|
| Duplicate authorisations, Q0408 | One row went to technical support. In the technical-minus-payments linear score, the word feature “app” contributed +1.883 and “bank” contributed −1.315. | Collect billing questions that mention an app alongside genuine app failures in different scenarios. |
| Discounts and coupons, Q0492–Q0495 | Three went to technical support, one to account support. Phrasing about a checkout action failing also describes a UI fault. Q0493's “ignores” favored technical over billing. | Label fresh price discrepancies and interface problems separately. Document a consistent rule based on the requested action. |
| Preorder billing time, Q0506, Q0507, Q0510 | Three went to order status. In Q0507, “ships” and “now” each favored order status over payments. | Collect new charge-timing and delivery-timing families with overlapping product vocabulary. |

Feature contributions equal TF-IDF value times the difference between two class coefficients. They are partial linear-score contributions. Other words, character features and intercepts also contribute. The probabilities are native model outputs and were not separately calibrated. Inspect the rows by ID in `test_predictions.csv`.

## Why three answerable questions were declined

| Question and gold section | Rank and evidence at the decision | What to try on new validation questions |
|---|---|---|
| “The return was approved after inspection. When should the money show up at my bank?” → Refund timing | Return label ranked first, cosine 0.2603, coverage 2/5. “Approved” and “return” matched. Refund timing ranked second, cosine 0.1756 and coverage 3/5. The first failed coverage. The correct passage also fell below minimum cosine. | Compare additional customer phrasings of policy concepts on independently authored examples. Lowering coverage alone would have accepted the wrong answer here. |
| “My box has already been dispatched. Is cancelling it still an option?” → After dispatch | Correct first section, cosine 0.2692. Only “dispatch” matched among parcel, dispatch, cancelling and option. Coverage 1/4 failed. | Validate consistent word forms and lower weighting for generic question words. Include unsupported delivery requests to measure false accepts. |
| “What days and hours can a person at support reply?” → Contact hours | Correct first section, cosine 0.2850. “Hour” and “support” matched. “Day”, “person” and “reply” did not. Coverage 2/5 failed. The passage conveys the schedule with weekday names and “answers messages.” | Test schedule vocabulary on fresh questions, including holiday and location exceptions absent from policy. |

The top section needs cosine ≥ 0.18 and coverage ≥ 0.44, plus the requested-detail checks. The first failure concerns ranking and admission. The next two are admission failures. Keeping these causes distinct explains why relaxing one cutoff is a poor fix. The frozen examples were used for diagnosis only.

## Fresh-data experiment

A single controlled comparison added 36 newly authored synthetic training examples (six per intent) to the original 840. The baseline was the saved classifier. The candidate cloned its settings and refit all classifier features on the augmented training corpus. Both were scored once on the same 36 fresh validation questions, six per intent, fixed before fitting. There was no architecture change, threshold search or new candidate evaluation on the frozen test. The 72 new questions use distinct IDs. There were no normalized duplicates against the original corpus. Maximum shingle cosine between the new train and validation sets was 0.3972.

| Model | Fresh accuracy | Fresh macro F1 | Payments recall on fresh questions |
|---|---:|---:|---:|
| Shipped pipeline | 35/36 | 0.9720 | 6/6 |
| Same configuration with 36 additional training questions | 35/36 | 0.9720 | 6/6 |

Both mislabeled “The receipt preview renders upside down on my tablet” as payments. The experiment provides no evidence of improvement. Its small synthetic validation set has a different difficulty profile from the frozen test. Six fresh payment cases are insufficient to show that the original payment weaknesses have been solved. The candidate was not deployed. Repeat with `python -m src.compare_fresh` and inspect `fresh_validation_predictions.csv`.

## Compatibility, memory and remaining uncertainties

- Windows 11 x64, Intel Core i5-12500H, 16 logical CPUs, 15.7 GiB physical RAM, CPython 3.14.6. All eight direct pins matched installed metadata. NumPy, pandas, scikit-learn and matplotlib each declare Python ≥3.11. The installed transitive SciPy 1.18.0 requires ≥3.12. Python 3.10 cannot use these exact direct pins. The local run satisfies the assignment's Python 3.10-or-above scope.
- Separate scratch processes sampled at 40 ms intervals reached 177.83 MiB during cleaning, 198.62 MiB during training and 165.25 MiB during retrieval tuning. The original training measurement was 198.71 MiB. These values measure the process working set. Very short peaks, browser memory and OS overhead are outside this measurement.
- Physical 4 GB and 8 GB machines, fresh dependency resolution on other Python releases, cross-platform timings and real customer accuracy were not verified. The dataset and policies are synthetic. A broader, independently collected benchmark is needed before making operational claims.
- The final set contains five deliberately unknown questions. Additional unanswerable near-misses would better measure false acceptance. The saved ranking, model and original benchmark files are unchanged.
- No upload facility is present. The app loads its fixed local model path. Joblib requires a trusted artifact. Archive membership and the supplied synthetic data were reviewed. Authorship, supervisor sign-off and live business policy accuracy cannot be established from automated tests.

## Reproduce the checks

From the project root in the verified Python environment:

```powershell
python -m pytest -q
python -m src.compare_fresh
Import-Csv reports/test_predictions.csv | Group-Object intent,predicted | Select-Object Name,Count
Import-Csv reports/retrieval_results.csv | Where-Object { $_.expected_document -and -not $_.cited_document } | Format-Table expected_section,retrieved_section,coverage
```

For a clean replay, start with a **second extracted copy**, then run `python -m src.preprocess`, `python -m src.train` and `python -m src.tune_retrieval`. Compare its split CSVs, validation results and retrieval settings with the supplied originals. A replay writes local artifacts. The audit did not rerun `src.evaluate` over the published files. The row-level frozen results and the 180 model outputs provided the independent check.

See `audit_inventory.csv` for the path, SHA-256 and assignment role of each original submission file. The original report checksum refers to its pre-audit version. The updated PDF, README and demo script are identified there as revisions.
