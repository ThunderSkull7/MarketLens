"""Reproducible sentiment evaluation script on the demo dataset."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

from marketlens.nlp.dataset import prepare_sentiment_dataset
from marketlens.nlp.sentiment import (
    MajorityBaselineModel,
    TfidfLogisticRegressionSentiment,
)


def main() -> None:
    data_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "raw"
        / "synthetic_feedback_demo.csv"
    )
    df = pd.read_csv(data_path)

    prepared = prepare_sentiment_dataset(
        df,
        text_column="review_text",
        rating_column="rating",
    )
    X_train, X_test, y_train, y_test = train_test_split(
        prepared["review_text"].tolist(),
        prepared["sentiment"].tolist(),
        test_size=0.2,
        random_state=42,
        stratify=prepared["sentiment"].tolist(),
    )

    baseline = MajorityBaselineModel()
    baseline.fit(X_train, y_train)
    base_preds = baseline.predict(X_test)
    base_acc = accuracy_score(y_test, base_preds)
    base_f1 = f1_score(y_test, base_preds, average="macro", zero_division=0)

    model = TfidfLogisticRegressionSentiment(max_features=5000, ngram_range=(1, 2))
    model.fit(X_train, y_train)
    model_preds = model.predict(X_test)
    model_acc = accuracy_score(y_test, model_preds)
    model_f1 = f1_score(y_test, model_preds, average="macro", zero_division=0)

    print(f"Dataset: {data_path.name}")
    print(f"Total rows: {len(df)} | Usable rows: {len(prepared)}")
    print("Label source: rating-derived weak labels (three_class)")
    print(f"Split: {len(X_train)} train / {len(X_test)} test (80/20)")
    print("-" * 60)
    print(f"Majority Baseline -> Accuracy: {base_acc:.4f}, Macro-F1: {base_f1:.4f}")
    print(f"TF-IDF + LogReg   -> Accuracy: {model_acc:.4f}, Macro-F1: {model_f1:.4f}")
    print("-" * 60)
    print("Per-class metrics (TF-IDF + LogReg):")
    print(classification_report(y_test, model_preds, zero_division=0))
    print("Confusion matrix (TF-IDF + LogReg):")
    print(confusion_matrix(y_test, model_preds))


if __name__ == "__main__":
    main()
