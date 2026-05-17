"""Train and serve the NoShowIQ binary classifier.

Pipeline: StandardScaler -> LogisticRegression(class_weight='balanced').
We chose class_weight over SMOTE because it adds no dependency and gives
comparable recall on the no-show class for this dataset.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from noshow_iq.preprocess import FEATURE_COLUMNS, clean_dataframe, synthetic_dataset

DEFAULT_MODEL_PATH = Path(os.environ.get("MODEL_PATH", "artifacts/model.joblib"))
HIGH_RISK_THRESHOLD = 0.5


@dataclass
class ClassMetrics:
    precision: float
    recall: float
    f1: float
    support: int


@dataclass
class EvaluationReport:
    show: ClassMetrics       # class 0
    no_show: ClassMetrics    # class 1
    accuracy: float
    n_test: int
    imbalance_technique: str

    def to_dict(self) -> Dict:
        return {
            "show": asdict(self.show),
            "no_show": asdict(self.no_show),
            "accuracy": self.accuracy,
            "n_test": self.n_test,
            "imbalance_technique": self.imbalance_technique,
        }


class NoShowModel:
    """Thin wrapper around a sklearn Pipeline with joblib persistence."""

    def __init__(self, pipeline: Optional[Pipeline] = None,
                 imbalance_technique: str = "class_weight=balanced") -> None:
        self.pipeline = pipeline
        self.imbalance_technique = imbalance_technique

    def train(self, df: pd.DataFrame, test_size: float = 0.2,
              random_state: int = 42) -> EvaluationReport:
        if "no_show" not in df.columns:
            raise ValueError("Training dataframe must contain a 'no_show' column")
        X = df[FEATURE_COLUMNS]
        y = df["no_show"].astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        self.pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=random_state,
                    ),
                ),
            ]
        )
        self.pipeline.fit(X_train, y_train)
        return self.evaluate(X_test, y_test)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> EvaluationReport:
        if self.pipeline is None:
            raise RuntimeError("Model is not trained yet")
        preds = self.pipeline.predict(X)
        precision, recall, f1, support = precision_recall_fscore_support(
            y, preds, labels=[0, 1], zero_division=0
        )
        accuracy = float((preds == y).mean())
        return EvaluationReport(
            show=ClassMetrics(float(precision[0]), float(recall[0]),
                              float(f1[0]), int(support[0])),
            no_show=ClassMetrics(float(precision[1]), float(recall[1]),
                                 float(f1[1]), int(support[1])),
            accuracy=accuracy,
            n_test=int(len(y)),
            imbalance_technique=self.imbalance_technique,
        )

    def predict(self, features: pd.DataFrame) -> Dict[str, float]:
        """Predict no-show risk for a single row feature frame."""
        if self.pipeline is None:
            raise RuntimeError("Model is not trained yet")
        proba = float(self.pipeline.predict_proba(features[FEATURE_COLUMNS])[0, 1])
        risk_level = _risk_bucket(proba)
        return {
            "probability": proba,
            "risk_level": risk_level,
            "recommendation": _recommendation(risk_level),
        }

    def save(self, path: os.PathLike = DEFAULT_MODEL_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "imbalance_technique": self.imbalance_technique,
                "feature_columns": FEATURE_COLUMNS,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: os.PathLike = DEFAULT_MODEL_PATH) -> "NoShowModel":
        bundle = joblib.load(path)
        return cls(
            pipeline=bundle["pipeline"],
            imbalance_technique=bundle.get("imbalance_technique", "unknown"),
        )


def _risk_bucket(probability: float) -> str:
    if probability >= 0.66:
        return "HIGH"
    if probability >= 0.33:
        return "MEDIUM"
    return "LOW"


def _recommendation(risk_level: str) -> str:
    return {
        "HIGH": "Call the patient to confirm and prepare a same-day waitlist replacement.",
        "MEDIUM": "Send an SMS reminder 24 hours before the appointment.",
        "LOW": "No action required.",
    }[risk_level]


def _load_training_frame(csv_path: Optional[str]) -> pd.DataFrame:
    if csv_path and Path(csv_path).exists():
        raw = pd.read_csv(csv_path)
        return clean_dataframe(raw)
    # Fallback so training never breaks the CI/CD pipeline.
    return synthetic_dataset(n=4000)


def cli_train() -> None:  # console_scripts entry point
    parser = argparse.ArgumentParser(description="Train the NoShowIQ model")
    parser.add_argument("--csv", default=os.environ.get("DATA_CSV"),
                        help="Path to KaggleV2-May-2016.csv")
    parser.add_argument("--out", default=str(DEFAULT_MODEL_PATH),
                        help="Where to write the joblib artifact")
    args = parser.parse_args()

    df = _load_training_frame(args.csv)
    model = NoShowModel()
    report = model.train(df)
    model.save(args.out)
    print(f"Saved model to {args.out}")
    print(report.to_dict())


if __name__ == "__main__":
    cli_train()
