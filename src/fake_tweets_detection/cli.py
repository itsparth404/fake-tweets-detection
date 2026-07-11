"""Command-line interface for training and using the baseline model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from .model import TweetClassifier, load_dataset


def train(args: argparse.Namespace) -> None:
    dataset = load_dataset(args.data)
    train_set, test_set = train_test_split(
        dataset, test_size=args.test_size, stratify=dataset["label"], random_state=42
    )
    model = TweetClassifier().fit(train_set["text"], train_set["label"])
    predictions = [item["label"] for item in model.predict(test_set["text"])]
    print(classification_report(test_set["label"], predictions, digits=3, zero_division=0))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output)
    print(f"Saved model to {args.output}")


def predict(args: argparse.Namespace) -> None:
    model: TweetClassifier = joblib.load(args.model)
    result = model.predict([args.text])[0]
    print(json.dumps(result, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or run a fake-tweet detection baseline.")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Train and evaluate a model from a labelled CSV.")
    train_parser.add_argument("--data", default="data/sample_tweets.csv", help="CSV with text,label columns.")
    train_parser.add_argument("--output", default="models/tweet_classifier.joblib", help="Model output path.")
    train_parser.add_argument("--test-size", type=float, default=0.25, help="Evaluation split proportion.")
    train_parser.set_defaults(func=train)

    predict_parser = commands.add_parser("predict", help="Classify one tweet with a saved model.")
    predict_parser.add_argument("--model", default="models/tweet_classifier.joblib", help="Saved model path.")
    predict_parser.add_argument("--text", required=True, help="Tweet text to classify.")
    predict_parser.set_defaults(func=predict)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
