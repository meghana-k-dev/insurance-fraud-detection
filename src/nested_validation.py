
"""Nested cross-validation for sampling-method comparison.

Sampling methods:
1. none
2. smote
3. random

The original 20% test split is never used.
All sampling happens inside training folds only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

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
from sklearn.model_selection import StratifiedKFold, train_test_split

import config
from src import data_loader
from src.hybrid_ensemble import META_FEATURES, BaseModelBundle
from src.preprocessing import to_model_frame


SAMPLING_METHODS = ["none", "smote", "random"]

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


def calculate_metrics(y_true, scores, threshold):
    predictions = (scores >= threshold).astype(int)

    return {
        "Threshold": float(threshold),
        "Accuracy": float(accuracy_score(y_true, predictions)),
        "Precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "Recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "F1-score": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "ROC-AUC": float(roc_auc_score(y_true, scores)),
        "PR-AUC": float(average_precision_score(y_true, scores)),
    }


def create_bundle(seed, sampling_method):
    return BaseModelBundle(
        rf_trees=config.RF_TREES,
        if_trees=config.IF_TREES,
        n_clusters=config.N_CLUSTERS,
        seed=seed,
        sampling_method=sampling_method,
    )


def run_nested_validation(
    data_path=None,
    outer_folds=5,
    inner_folds=5,
    diagnostic_threshold=0.15,
):
    if outer_folds < 2 or inner_folds < 2:
        raise ValueError("Both fold counts must be at least 2.")

    if not 0 < diagnostic_threshold < 1:
        raise ValueError("Threshold must be between 0 and 1.")

    print("Loading real dataset...")

    path = Path(data_path) if data_path else config.DEFAULT_DATA_PATH
    raw = data_loader.load_raw_csv(path)

    X_raw, y, cleaning = data_loader.clean_dataset(raw)
    X_frame = to_model_frame(X_raw)

    # Reproduce the original train/test split.
    X_train, X_test, y_train, y_test = train_test_split(
        X_frame,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )

    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True).to_numpy(dtype=int)

    # Original test set is deliberately not used.
    del X_test, y_test

    if len(np.unique(y_train)) != 2:
        raise ValueError("Both fraud and genuine classes are required.")

    print(f"Training rows for nested CV: {len(y_train)}")
    print(f"Fraud rate: {y_train.mean():.2%}")
    print(f"Outer folds: {outer_folds}")
    print(f"Inner folds: {inner_folds}")
    print(f"Sampling methods: {SAMPLING_METHODS}")

    # Create a prediction array for every sampling/model combination.
    pooled_predictions = {
        f"{sampling} | {experiment}": np.zeros(len(y_train))
        for sampling in SAMPLING_METHODS
        for experiment in EXPERIMENTS
    }

    # Same outer folds are used for every sampling method.
    outer_cv = StratifiedKFold(
        n_splits=outer_folds,
        shuffle=True,
        random_state=config.RANDOM_STATE,
    )

    outer_splits = list(outer_cv.split(X_train, y_train))

    # Run each sampling method independently.
    for sampling_method in SAMPLING_METHODS:

        print("\n" + "=" * 65)
        print(f"SAMPLING METHOD: {sampling_method.upper()}")
        print("=" * 65)

        for outer_i, (outer_tr, outer_va) in enumerate(
            outer_splits, start=1
        ):
            print(f"\nOuter fold {outer_i}/{outer_folds}")

            X_outer_train = X_train.iloc[outer_tr]
            X_outer_valid = X_train.iloc[outer_va]

            y_outer_train = y_train[outer_tr]
            y_outer_valid = y_train[outer_va]

            minority = int(
                np.bincount(y_outer_train, minlength=2).min()
            )
            k_inner = min(inner_folds, minority)

            if k_inner < 2:
                raise ValueError(
                    "Not enough minority-class claims for inner CV."
                )

            # Generate inner out-of-fold meta-features.
            print("  Generating inner OOF features...")

            inner_oof = np.zeros(
                (len(y_outer_train), len(META_FEATURES)),
                dtype=float,
            )

            inner_cv = StratifiedKFold(
                n_splits=k_inner,
                shuffle=True,
                random_state=config.RANDOM_STATE + outer_i,
            )

            for inner_i, (inner_tr, inner_va) in enumerate(
                inner_cv.split(X_outer_train, y_outer_train),
                start=1,
            ):
                print(
                    f"    Inner fold {inner_i}/{k_inner}: "
                    "fitting base models"
                )

                seed = (
                    config.RANDOM_STATE
                    + outer_i * 100
                    + inner_i
                )

                bundle = create_bundle(seed, sampling_method)

                bundle.fit(
                    X_outer_train.iloc[inner_tr],
                    y_outer_train[inner_tr],
                )

                inner_oof[inner_va] = bundle.meta_features(
                    X_outer_train.iloc[inner_va]
                )

            # Fit final base models on the complete outer training fold.
            print("  Fitting final base models...")

            final_bundle = create_bundle(
                config.RANDOM_STATE + outer_i * 100 + 99,
                sampling_method,
            )

            final_bundle.fit(X_outer_train, y_outer_train)

            outer_valid_meta = final_bundle.meta_features(
                X_outer_valid
            )

            # Evaluate all ensemble configurations.
            print("  Evaluating ensemble configurations...")

            for experiment_name, selected_features in EXPERIMENTS.items():

                indices = [
                    META_FEATURES.index(feature)
                    for feature in selected_features
                ]

                train_meta = inner_oof[:, indices]
                valid_meta = outer_valid_meta[:, indices]

                meta_learner = LogisticRegression(
                    max_iter=1000,
                    random_state=config.RANDOM_STATE + outer_i,
                )

                meta_learner.fit(train_meta, y_outer_train)

                probabilities = meta_learner.predict_proba(
                    valid_meta
                )[:, 1]

                result_name = (
                    f"{sampling_method} | {experiment_name}"
                )

                pooled_predictions[result_name][outer_va] = probabilities

    # Calculate pooled outer-fold metrics.
    print("\nCalculating pooled outer-fold metrics...")

    rows = []

    for experiment_name, scores in pooled_predictions.items():

        metrics = calculate_metrics(
            y_train,
            scores,
            diagnostic_threshold,
        )

        sampling_method, model_name = experiment_name.split(" | ", 1)

        metrics["Sampling method"] = sampling_method
        metrics["Experiment"] = model_name
        metrics["Outer folds"] = outer_folds
        metrics["Inner folds"] = inner_folds

        rows.append(metrics)

    results = pd.DataFrame(rows)

    columns = [
        "Sampling method",
        "Experiment",
        "Outer folds",
        "Inner folds",
        "Threshold",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "PR-AUC",
    ]

    results = results[columns]

    # Save results.
    reports_dir = Path(config.REPORTS_DIR)
    reports_dir.mkdir(parents=True, exist_ok=True)

    results_path = reports_dir / "nested_cv_results.csv"
    predictions_path = reports_dir / "nested_cv_predictions.csv"

    results.to_csv(results_path, index=False)

    prediction_frame = pd.DataFrame({
        "y_true": y_train,
    })

    for name, scores in pooled_predictions.items():
        safe_name = (
            name.lower()
            .replace(" ", "_")
            .replace("+", "plus")
            .replace("|", " ")
            .strip()
            .replace(" ", "_")
        )

        prediction_frame[safe_name] = scores

    prediction_frame.to_csv(predictions_path, index=False)

    print("\nNESTED CROSS-VALIDATION RESULTS")
    print(results.round(3).to_string(index=False))

    print(f"\nResults saved: {results_path}")
    print(f"Predictions saved: {predictions_path}")
    print("\nOriginal test set was not used.")


def main():
    parser = argparse.ArgumentParser(
        description="Nested CV for insurance fraud detection."
    )

    parser.add_argument("--data", help="Path to the original real CSV.")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.15)

    args = parser.parse_args()

    run_nested_validation(
        data_path=args.data,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        diagnostic_threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
