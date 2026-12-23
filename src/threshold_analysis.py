
"""Analyze hybrid-model thresholds using saved test predictions.

IMPORTANT:
This is a diagnostic analysis of the test set.
Do not use these results to select the final production threshold.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)

import config


THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]


def analyze_thresholds(predictions_path=None):
    if predictions_path is None:
        predictions_path = (
            Path(config.REPORTS_DIR)
            / config.TEST_PREDICTIONS_FILENAME
        )

    predictions_path = Path(predictions_path)

    if not predictions_path.exists():
        raise FileNotFoundError(
            f"Predictions file not found: {predictions_path}\n"
            "Run python -m src.train first."
        )

    df = pd.read_csv(predictions_path)

    required = {"y_true", "hybrid_probability"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Predictions file is missing columns: {sorted(missing)}"
        )

    y_true = df["y_true"].to_numpy(dtype=int)
    scores = df["hybrid_probability"].to_numpy(dtype=float)

    if not np.isfinite(scores).all():
        raise ValueError("Hybrid probabilities contain invalid values.")

    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError("y_true must contain only 0 and 1.")

    if len(np.unique(y_true)) < 2:
        raise ValueError("Both genuine and fraud classes are required.")

    results = []

    for threshold in THRESHOLDS:
        predictions = (scores >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).ravel()

        precision = precision_score(
            y_true, predictions, zero_division=0
        )
        recall = recall_score(
            y_true, predictions, zero_division=0
        )
        f1 = f1_score(
            y_true, predictions, zero_division=0
        )

        fpr = fp / (fp + tn) if (fp + tn) else 0.0

        results.append({
            "Threshold": threshold,
            "Accuracy": accuracy_score(y_true, predictions),
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "FPR": fpr,
            "True Positives": tp,
            "False Positives": fp,
            "False Negatives": fn,
            "True Negatives": tn,
        })

    results_df = pd.DataFrame(results)

    # Ranking is descriptive only; do not select a production
    # threshold using the test set.
    print("\nTHRESHOLD ANALYSIS")
    print("=" * 100)
    print(results_df.round(3).to_string(index=False))

    try:
        print(
            "\nTest-set PR-AUC (threshold independent): "
            f"{average_precision_score(y_true, scores):.3f}"
        )
        print(
            "Test-set ROC-AUC (threshold independent): "
            f"{roc_auc_score(y_true, scores):.3f}"
        )
    except ValueError:
        print("\nAUC metrics could not be calculated.")

    output_path = (
        Path(config.REPORTS_DIR) / "threshold_analysis.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    print(f"\nSaved threshold results to: {output_path}")


if __name__ == "__main__":
    analyze_thresholds()
