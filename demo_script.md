# Demo walkthrough

The supplied MP4 runs about 5 minutes 50 seconds. It records the local Streamlit application and real Python command output, with synthetic English narration. To give your own walkthrough, launch the app from the project root and keep a second terminal open in the same environment.

| Time | Show | Explain in your own words |
|---|---|---|
| 0:00–0:34 | Support desk and policy library | What this fictional shop can answer and why account lookups are outside its scope. |
| 0:34–1:11 | Split counts and quality summary | Pick a family in the raw CSV. Its five members have one split. Explain how a row-wise shuffle would leak wording. |
| 1:11–1:50 | Load the saved model and classify a payment question | The pipeline stores both fitted TF-IDF features and classifier. Compare the validation F1 and size of the best LinearSVC. |
| 1:50–2:21 | Click **How can I download a receipt?** | Point to the predicted intent and probability. Explain why that score cannot decide whether the library answers the question. |
| 2:21–2:53 | Expand **Read source section** | Check the heading, filename, similarity and passage against the answer. |
| 2:53–3:28 | Expand **Inspect top 3 matches** | Explain cosine similarity and why term coverage can prevent a plausible but unsupported answer. |
| 3:28–4:01 | Enter **Who designed your logo?** | Read the refusal and show the previous question still in history. |
| 4:01–4:38 | Open the measured results | Compare 14/15 first-ranked hits to 12/15 answered correctly. Discuss one held-out classification error. |
| 4:38–5:14 | Run the tests | Show the actual test output. Open one test and explain what defect would cause it to fail. |
| 5:14–5:50 | Rebuild the index and reset the chat | Verify the section count, empty history and available document list. |

## Spoken rehearsal script

**0:00–0:34 · Open the app.** “Imagine you bought something from Northline and need help. This is a fictional shop with twelve short policies. You can ask a question in everyday English, see which team might handle it, and check the exact paragraph behind the answer. Everything you’ll see is running on this computer. Let me start with how the assistant learned to tell a payment question from a delivery question.”

**0:34–1:11 · Show the split table.** “There are two hundred questions per category. A family starts with one customer situation described a few different ways. If I put ‘Where is my parcel?’ in training and a near-identical message in testing, the score could mostly reward the familiar wording. I split whole families. Each category contributed 140 questions to training, 30 to validation and 30 to the final test. You can check the group IDs yourself in the CSV.”

**1:11–1:50 · Load the model.** “Here I load the small pipeline already saved on disk. Watch what happens when I ask which cards the shop accepts. Python returns a label and a probability. The pipeline has already learned its vocabulary, so opening the app takes no training. I tried Logistic Regression and LinearSVC. On the validation questions, the best combination used Logistic Regression, single words and small pieces of words. Those shorter pieces help related spellings share features.”

**1:50–2:21 · Click the receipt example.** “I’ll ask where I can download a receipt. Payments is the predicted topic. The percentage below the reply is the classifier’s preference among six categories. The question still has to go through document search. That matters because the assistant can easily recognise a billing question about a policy the shop has never written.”

**2:21–2:53 · Open the source.** “Here is the receipt policy. It says to wait until the payment settles, open the order in Purchase history and select Download receipt. Compare that wording with the answer above. They match. The filename and section heading give me somewhere to check. If a policy changes, the maintainer edits this document and rebuilds the index.”

**2:53–3:28 · Open the three matches.** “The other sections are visible here too. Cosine similarity measures how closely the question and passage line up in their TF-IDF representation. The app also checks how many important query terms the best section covers. A heading can look promising while its passage is missing the detail the customer needs. I chose the thresholds on separate validation questions that included both known and unknown answers.”

**3:28–4:01 · Type the logo question.** “Who designed your logo? There is no designer credited in these policies. Here’s the refusal, and there’s no source attached to it. If I expand the diagnostic panel, I can still inspect the nearest sections. Scroll up a little and the receipt answer is still there. The history belongs to this browser session.”

**4:01–4:38 · Show the results.** “The classifier got 156 of 180 held-out questions right. Its biggest recall problem was payments. Some customers asked when they would be billed using words about shipping. For search, the right section was in the top three for every answerable question, yet only twelve got a cited answer. The audit traces the other three. All five deliberately unknown questions were declined. Five examples give us a starting point for more testing.”

**4:38–5:14 · Run pytest.** “Here’s the test command. While it runs, look at the source-citation test. It checks the named section and compares the reply with the actual passage. Another test starts the app with a missing classifier and checks that document search still works. Wait for the summary and read the count shown by this run. The audited build passed all twenty-six.”

**5:14–5:50 · Rebuild and reset.** “Rebuild reports twenty-five indexed sections. Reset clears our conversation and brings the starter questions back. The model remains available for the next chat. To explore this independently, pick a new question, predict which evidence the app will need, then check the source. If you want to improve it, record your changes and try them on fresh examples before drawing conclusions.”

## Commands for a live demonstration

```powershell
python -m streamlit run app.py
```

In the second terminal:

```powershell
Get-Content reports/split_counts.csv
python -c "from src.predict import load_model, predict_intent; print(predict_intent(load_model(), 'Which payment cards are accepted?'))"
Get-Content reports/metrics.json
python -m pytest -q
```

## Viva practice

- Why can word and character features help with different customer phrasings? Which of the nine configurations actually improved validation performance?
- Follow a query from raw text to a saved class probability. Where do the label, response and group ID drop out of the feature pipeline?
- Look up a final retrieval row with the correct first section and an empty citation. Which gate declined it? Would lowering the threshold also increase unsupported answers?
- Compare accuracy and macro F1. Why are they close here, and why could a future, imbalanced dataset change that?
- Explain why reproducing the same test score after tuning on that test set would be misleading. Use validation or newly collected questions for your next experiment.

The dataset, code, report and walkthrough were developed with AI assistance. Repeat the commands and inspect the examples so that your own presentation accurately reflects what you understand.
