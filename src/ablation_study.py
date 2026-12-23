
"""Ablation study for the hybrid insurance fraud detection model.

Run from the project folder:
    python -m src.ablation_study

Uses the saved real-data model and reproduces the original stratified split.
Does not modify the trained model or tune thresholds on the test set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

import config
from src import data_loader
from src.hybrid_ensemble import META_FEATURES
from src.preprocessing import to_model_frame


EXPERIMENTS = {
    "RF only": ["rf_probability"],
    "RF + DT": ["rf_probability", "dt_probability"],
    "RF + DT + IF": [
        "rf_probability",
        "dt_probability",
        "isolation_forest_score",
    ],
    "RF + DT + K-Means": [
        "rf_probability",
        "dt_probability",
        "kmeans_cluster_risk",
    ],
    "Complete Hybrid": META_FEATURES,
}


def load_data(data_path):
    raw = data_loader.load_raw_csv(data_path)
    X_raw, y, _ = data_loader.clean_dataset(raw)
    X_frame = to_model_frame(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X_frame,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )

    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True).to_numpy(),
        y_test.reset_index(drop=True).to_numpy(),
    )


def calculate_metrics(y_true, scores, threshold=0.5):
    predictions = (scores >= threshold).astype(int)

    return {
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_true, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_true, scores),
        "PR-AUC": average_precision_score(y_true, scores),
    }


def run_ablation(data_path=None):
    model_path = config.MODELS_DIR / config.MODEL_FILENAME
    metadata_path = config.MODELS_DIR / config.METADATA_FILENAME

    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "Saved model or metadata not found. Run python -m src.train first."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if metadata.get("synthetic_data"):
        raise ValueError(
            "Ablation must use the real dataset, not synthetic demo data."
        )

    print("Loading saved model...")
    model = joblib.load(model_path)

    print("Recreating the original train/test split...")
    X_train, X_test, y_train, y_test = load_data(
        Path(data_path) if data_path else config.DEFAULT_DATA_PATH
    )

    if len(y_train) != len(model.oof_labels_):
        raise ValueError(
            "Training row count does not match the saved model's OOF data."
        )

    if not np.array_equal(y_train, model.oof_labels_):
        raise ValueError(
            "Training labels do not match the saved model. "
            "Check that the same dataset and split are being used."
        )

    print("Generating test-set base-model scores...")
    test_components = model.predict_components(X_test)

    if list(test_components.columns) != META_FEATURES:
        raise ValueError("Unexpected base-model feature order.")

    results = []

    for experiment_name, selected_features in EXPERIMENTS.items():
        print(f"Running: {experiment_name}")

        indices = [
            META_FEATURES.index(feature)
            for feature in selected_features
        ]

        train_meta = model.oof_meta_features_[:, indices]
        test_meta = test_components[selected_features].to_numpy()

        meta_learner = LogisticRegression(
            max_iter=1000,
            random_state=config.RANDOM_STATE,
        )

        meta_learner.fit(train_meta, y_train)

        probabilities = meta_learner.predict_proba(test_meta)[:, 1]

        metrics = calculate_metrics(
            y_test,
            probabilities,
            threshold=0.5,
        )

        metrics["Experiment"] = experiment_name
        metrics["Components"] = ", ".join(selected_features)

        results.append(metrics)

    results_df = pd.DataFrame(results)

    columns = [
        "Experiment",
        "Components",
        "Threshold",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "PR-AUC",
    ]

    results_df = results_df[columns]

    reports_dir = Path(config.REPORTS_DIR)
    reports_dir.mkdir(parents=True, exist_ok=True)

    output_path = reports_dir / "ablation_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\nABLATION STUDY RESULTS")
    print(
        results_df.drop(columns=["Components"])
        .round(3)
        .to_string(index=False)
    )

    print(f"\nSaved results to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run the hybrid model ablation study."
    )
    parser.add_argument(
        "--data",
        help="Path to the same real CSV used for model training.",
    )
    args = parser.parse_args()

    run_ablation(args.data)


if __name__ == "__main__":
    main()
