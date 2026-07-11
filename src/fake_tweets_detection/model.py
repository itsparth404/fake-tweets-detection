"""Training and inference helpers for a transparent text-classification baseline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


REQUIRED_COLUMNS = {"text", "label"}


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read a labelled tweet CSV and validate its required columns.

    Labels must be ``real`` or ``fake``. Empty tweets are removed so that
    downstream vectorisation receives meaningful text.
    """
    dataset = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(dataset.columns)
    if missing:
        raise ValueError(f"Dataset is missing required column(s): {', '.join(sorted(missing))}")

    dataset = dataset.loc[:, ["text", "label"]].dropna().copy()
    dataset["text"] = dataset["text"].astype(str).str.strip()
    dataset["label"] = dataset["label"].astype(str).str.strip().str.lower()
    dataset = dataset[dataset["text"].ne("")]
    invalid_labels = set(dataset["label"].unique()) - {"real", "fake"}
    if invalid_labels:
        raise ValueError("Labels must be either 'real' or 'fake'.")
    if dataset["label"].nunique() < 2:
        raise ValueError("Dataset must contain both 'real' and 'fake' labels.")
    return dataset.reset_index(drop=True)


@dataclass
class TweetClassifier:
    """A TF-IDF + logistic-regression baseline for labelled tweet text."""

    pipeline: Pipeline | None = None

    def fit(self, texts: Iterable[str], labels: Iterable[str]) -> "TweetClassifier":
        self.pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                ("classifier", LogisticRegression(max_iter=1_000, class_weight="balanced", random_state=42)),
            ]
        )
        self.pipeline.fit(list(texts), list(labels))
        return self

    def predict(self, texts: Iterable[str]) -> list[dict[str, float | str]]:
        if self.pipeline is None:
            raise RuntimeError("Model is not trained. Call fit() or load a saved model first.")
        text_list = list(texts)
        labels = self.pipeline.predict(text_list)
        probabilities = self.pipeline.predict_proba(text_list)
        classes = list(self.pipeline.classes_)
        fake_index = classes.index("fake")
        return [
            {"label": str(label), "fake_probability": round(float(probability[fake_index]), 4)}
            for label, probability in zip(labels, probabilities)
        ]
