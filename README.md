# Fake Tweets Detection

A small, reproducible baseline for classifying labelled tweet text as **real** or **fake**. It trains a TF-IDF feature extractor with logistic regression and includes a command-line interface, sample data, and automated tests.

> **Important:** This is an educational baseline, not a fact-checking system. A prediction reflects patterns in the training data; it does not establish whether a claim is true. Do not use it for moderation, safety, legal, financial, medical, or other high-impact decisions without rigorous validation and human review.

## What is included

- A clean Python package in `src/`
- A train/evaluate and prediction CLI
- A balanced illustrative dataset in `data/sample_tweets.csv`
- Unit tests and install metadata
- The original exploratory NLP notebooks in `notebooks/`

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/itsparth404/fake-tweets-detection.git
cd fake-tweets-detection
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
fake-tweets train
fake-tweets predict --text "Win unlimited money now by clicking this link"
```

Training prints evaluation metrics and saves a model to `models/tweet_classifier.joblib` (ignored by Git).

## Use your own dataset

Provide a CSV with exactly these required columns:

| Column | Description |
| --- | --- |
| `text` | Tweet or post content |
| `label` | `real` or `fake` |

```bash
fake-tweets train --data path/to/tweets.csv --output models/custom_model.joblib
fake-tweets predict --model models/custom_model.joblib --text "Text to classify"
```

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Project layout

```text
src/fake_tweets_detection/  application code
data/                       illustrative labelled samples
tests/                      automated checks
notebooks/                  original NLP exploration notebooks
```

## Limitations and responsible use

The sample dataset is deliberately small and synthetic, so its reported metrics are only a smoke test of the pipeline. For any real study, use a documented, consent-aware dataset; evaluate against a representative held-out set; inspect errors and class imbalance; and record model/data limitations. Treat outputs as a triage signal for a qualified reviewer, never as proof.

## License

This project is available under the [MIT License](LICENSE).
