import pandas as pd
import pytest

from fake_tweets_detection.model import TweetClassifier, load_dataset


def test_classifier_returns_label_and_probability():
    model = TweetClassifier().fit(
        ["official report published today", "win cash now click this link"], ["real", "fake"]
    )
    prediction = model.predict(["click now for cash"])[0]
    assert prediction["label"] in {"real", "fake"}
    assert 0.0 <= prediction["fake_probability"] <= 1.0


def test_load_dataset_rejects_invalid_label(tmp_path):
    path = tmp_path / "tweets.csv"
    pd.DataFrame({"text": ["hello", "world"], "label": ["real", "unknown"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Labels must"):
        load_dataset(path)
