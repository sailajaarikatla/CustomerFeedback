# Coralstone Hotels customer feedback analysis (prototype)

Working code for the system proposed in *Ethical and Strategic NLP Recommendations for
Customer Feedback Analysis*. It follows the workflow in Figure 1 of the paper: feedback is
cleaned, tagged by language and redacted, then sent to three models (sentiment by aspect,
topic discovery and urgency detection). Urgent comments go to a human review queue, and
everything else is aggregated by hotel and team on a manager dashboard.

Coralstone Hotels and all sample data are fictional.

## Where each part of the paper lives

| Paper | Code |
|---|---|
| Call recordings converted to text | `src/feedback/transcribe.py` (faster-whisper) |
| Remove duplicates and spam, detect language (fastText) | `src/feedback/ingest.py` |
| Mask guest data (Presidio), replace staff names with `<STAFF>` | `src/feedback/redact.py` |
| Split into sentences | `src/feedback/sentences.py` |
| Sentiment for each of 12 aspects (XLM-RoBERTa) | `src/feedback/absa.py`, `train/train_absa.py` |
| Weekly topic discovery on negative comments (BERTopic) | `src/feedback/topics.py` |
| Urgency classifier tuned for 95% recall, human review | `src/feedback/urgency.py`, `train/train_urgency.py` |
| Review within three business days | `src/feedback/review.py` |
| Results by hotel and team only; 90-day retention; deletion requests; audit log | `src/feedback/store.py` |
| Macro F1 by language, urgency recall, counterfactual bias tests | `src/feedback/evaluate.py` |
| Dashboard with confidence, source comments, one-click error reports | `dashboard/app.py` |
| Manager corrections feed retraining | `train/export_training_data.py` |
| Model cards | `src/feedback/model_card.py`, `docs/model_card_template.md` |
| Settings (aspects, thresholds, retention, review days) | `config.yaml` |

## Quick start (no GPU needed, about two minutes)

Until the transformer models are trained, the pipeline uses a keyword baseline for sentiment
and urgency, so everything below runs on any laptop, including a Mac without a GPU.

```bash
pip install -r requirements.txt
pip install -e .                      # installs the `feedback` command

feedback run --input data/sample_feedback.csv     # analyze the sample comments
feedback review                                   # urgent comments waiting for a person
feedback report --by team                         # aspect results by team
feedback topics --days 3650 --min-topic-size 3    # topic discovery (sample data is small)
feedback evaluate --absa data/labeled_aspects.csv --urgency data/labeled_urgency.csv
feedback retention                                # delete comment text older than 90 days
feedback delete-guest --ids FB-1007               # guest deletion request
streamlit run dashboard/app.py                    # manager dashboard
pytest -q                                         # 14 tests
```

Without installing, use `PYTHONPATH=src python -m feedback.pipeline <command>` instead of `feedback`.

On the sample data, the run drops one duplicate and two spam posts, scores the English and
Spanish comments, flags six comments for review with a due date three business days out,
and topic discovery groups the airport shuttle complaints, a problem none of the 12 aspects
covers.

## Full models (as described in the paper)

```bash
pip install -r requirements-ml.txt
python -m spacy download en_core_web_lg          # for Presidio
# optional: download lid.176.ftz from fasttext.cc into models/

# 1. Label about 6,000 sentences in the format of data/labeled_aspects.csv
#    and a set of urgent / not urgent comments like data/labeled_urgency.csv.
python train/train_absa.py --data data/labeled_aspects_full.csv --out models/absa
python train/train_urgency.py --data data/labeled_urgency_full.csv --out models/urgency
#    train_urgency.py picks the threshold that reaches 95% recall and saves threshold.json.
#    Both scripts write metrics.json and MODEL_CARD.md next to the model.

# 2. Run the pipeline. It uses the trained models automatically when the folders exist.
feedback run --input data/new_feedback.csv
feedback evaluate --absa data/labeled_aspects_test.csv --urgency data/labeled_urgency_test.csv
```

The labeled files in `data/` are tiny examples of the format. They are not enough to train
a useful model.

## Running on a Mac (or any computer) without a GPU

**You do not need a GPU for the quick start.** The pipeline, dashboard, evaluation and tests
all run on an ordinary processor. A GPU only matters for *training* the transformer models.
Once trained, the models also run fine on a CPU: about a thousand comments a day is a few
minutes of work.

For training, pick one of these:

1. **Apple Silicon Mac (M1, M2, M3 or M4).** These have a built-in GPU that PyTorch uses
   through Metal (MPS). `pip install torch` installs the right build, and the training scripts
   print `Training ... on mps` when it is in use.
2. **Any Mac, CPU only: use the smaller model.**
   ```bash
   python train/train_absa.py --data data/labeled_aspects_full.csv --out models/absa --preset cpu
   python train/train_urgency.py --data data/labeled_urgency_full.csv --out models/urgency --preset cpu
   ```
   `--preset cpu` swaps XLM-RoBERTa for the smaller `distilbert-base-multilingual-cased`,
   halves the input length and caps training at three epochs. Expect lower accuracy than the
   paper's model, and expect the full 6,000-sentence set to take hours rather than minutes, so
   run it overnight. The sample files train in a few minutes.
3. **Free cloud GPU: Google Colab.** Open `train/train_on_colab.ipynb` in Colab, choose a T4 GPU,
   upload the project zip and run the cells. It trains both models with the paper's settings and
   gives you `models.zip` to unzip back into this folder. Upload only redacted text.

Intel Macs can only install PyTorch up to version 2.2. If `pip install -r requirements-ml.txt`
fails there, use option 3.

## Input format

CSV with columns `feedback_id, source, hotel_id, team, received_at, star_rating, text`.
`source` is one of `review, survey, call, social, email`. `team` and `star_rating` may be
empty. Call recordings can be turned into this format with
`feedback transcribe --audio-dir calls/ --hotel-id H03 --out data/calls.csv`.

## Privacy and ethics safeguards in the code

- **Redaction before anything is stored.** Unredacted text is dropped right after masking; only
  redacted text reaches the database.
- **No individual employee results.** Staff names become `<STAFF>`, and `Store.aggregate`
  refuses any grouping other than hotel or team.
- **Retention.** `feedback retention` deletes comment and sentence text after 90 days and keeps
  only aggregate results.
- **Deletion requests.** `feedback delete-guest` removes a comment everywhere, blocks it from
  being imported again, and excludes it from all training sets.
- **People make the decisions.** Urgent comments wait in a review queue. The system never
  replies to guests, issues refunds or blocks anyone.
- **Low confidence goes to a person.** Results below the confidence threshold are marked for
  review (sarcasm is a common cause).
- **Bias tests.** `feedback evaluate` swaps names from different groups and gendered words and
  reports any change in scores. Replace the name lists in `config.yaml` with lists approved by
  Coralstone's diversity and legal teams.
- **Transparency.** The dashboard shows confidence, links every score to its anonymized comment,
  shows model cards, and keeps an audit log of runs, reviews, reports and deletions.

## What has been tested

The pipeline, privacy jobs, evaluation, dashboard (with Streamlit's headless test runner)
and the 14 unit tests were run on the sample data with the keyword baseline. The training
data preparation was checked, but the two training scripts and the Presidio, BERTopic,
fastText and faster-whisper paths were written against those libraries' current APIs and not
run, because they need model downloads. Train on the sample files first (a few minutes, even
on a CPU with `--preset cpu`) to confirm your setup before labeling more data.

## Suggested pilot

Eight weeks at six hotels where many guests write in Spanish. Compare the system's labels
with analysts' labels to set the accuracy and urgency thresholds before rolling out to all
42 hotels.
