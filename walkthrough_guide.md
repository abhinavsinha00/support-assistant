# Preparing for a 15-minute internship walkthrough

Open the app and two tabs in your editor before you start. Keep `reports/project_report.pdf` and `reports/retrieval_results.csv` visible. Start with the trained model. A full retraining run is available if the reviewer asks.

| Time | Action | What to explain or demonstrate |
|---|---|---|
| 0:00–1:00 | Show the receipt example | A shopper gets the policy wording and a source. A support team also gets an intent. Point to the probability and the separate similarity score. |
| 1:00–3:00 | Show one family in the cleaned CSV and its training split | Read two phrasings aloud. The shared family is the unit of splitting because the questions reuse the same situation. Show 240 families across 1,200 rows. Only question text enters the model. |
| 3:00–5:00 | Open page 2 of the report and `src/train.py` | Explain how TF-IDF downweights common words. Word features distinguish topics. Character fragments let similar spellings share evidence. Nine configurations ran on a CPU. Macro F1 gives each intent equal weight. |
| 5:00–7:00 | Trace one correct answer from input to source | In `src/assistant.py`, find the calls to intent prediction, ranking and the evidence check. Open `documents/payment_methods.md`. Show that the cited passage is the returned answer and that an incorrect intent would still leave every document searchable. |
| 7:00–9:00 | Compare a refusal with a missed answer | Ask the logo question. Then show the cancellation row in the evaluation CSV. The correct section ranked first. Only “dispatch” survived as a shared term out of four. Explain how lowering coverage could also admit a wrong passage. |
| 9:00–11:00 | Show the payments row of the confusion matrix | Read the row across: 22 correct, three sent to order status, one to account support, four to technical support. Explain why “charge a preorder” contains cues about two intents. The task is to identify what the person is asking about. |
| 11:00–12:30 | Open the fresh-data comparison | Both models got 35/36 right, including all six new payment queries. Both called the upside-down receipt preview a payment issue. The sample shows why a six-for-six payment result alone cannot settle the question of improvement. |
| 12:30–14:00 | Run `python -m pytest -q`, then reset the chat | Read one assertion while tests run. Show the executed result. Explain one-time load, cached search vectors and the timing boundary. The warm benchmark excludes browser rendering. |
| 14:00–15:00 | Take questions | Discuss the synthetic dataset, correlated family members and small retrieval benchmark. Suggest an independently authored set of mixed billing and software issues for the next iteration. |

### Six questions to rehearse

1. **Where could leakage enter?** Two paraphrases could land in different splits, or a vectorizer could learn a test-set vocabulary. Show the family assignment in `preprocess.py` and the call to fit on the training split in `train.py`.
2. **What does 91.67% payment precision mean?** The classifier predicted payments 24 times and was correct 22 times. Recall asks a different question: it found 22 of the 30 actual payment questions.
3. **Why can 100% citation correctness coexist with 80% grounded answer delivery?** Check the denominators. Twelve replies cited a passage and all twelve citations matched the expected section. Fifteen questions had answers in the library.
4. **How do you know “app” mattered in the bank example?** Multiply its word TF-IDF value by the difference between the technical and payment coefficients. Its contribution favored technical support. Other words, characters and the class intercepts also affect the final decision.
5. **Could this run on my 4 GB laptop?** The audit observed a roughly 199 MiB training-process peak. Browser, OS and other applications consume additional memory. A physical 4 GB machine still needs an end-to-end test.
6. **Would you promote the augmented classifier?** The fresh validation comparison tied. An independent larger evaluation that includes new topics and difficult overlaps would be needed to justify replacing the deployed model.

### Commands to keep handy

From the project root with the project environment active:

```powershell
python -m streamlit run app.py
```

In the second terminal:

```powershell
Import-Csv data/processed/cleaned.csv | Where-Object group_id -eq 'payments-02' | Format-Table split,user_query -Wrap
Import-Csv reports/test_predictions.csv | Where-Object { $_.intent -eq 'payments' -and $_.predicted -ne 'payments' } | Format-Table query_id,user_query,predicted -Wrap
Import-Csv reports/retrieval_results.csv | Where-Object { $_.expected_document -and -not $_.cited_document } | Format-Table expected_section,retrieved_section,similarity,coverage
python -m src.compare_fresh
python -m pytest -q
```

If time is short, show one real failure instead of reading all the metrics aloud. Trace the question through the pipeline and explain what evidence would justify changing it.
