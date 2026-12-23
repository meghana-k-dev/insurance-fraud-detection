
"""Final evaluation using the selected validation configuration.

Architecture: Complete Hybrid
Sampling: Random Oversampling
Threshold: 0.15
Test split: Original stratified 20% holdout

Existing training files and reports are not overwritten.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

import config
from sklearn.model_selection import train_test_split

from src import data_loader
from src.evaluate import (
    build_markdown_report,
    evaluate_on_test,
    metrics_table,
)
from src.hybrid_ensemble import HybridFraudEnsemble
from src.preprocessing import build_schema, to_model_frame
from src.visualizations import save_static_figures


def run_final_evaluation(data_path=None, threshold=0.15):

    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between 0 and 1.")

    # Separate output folders protect existing project artifacts.
    models_dir = Path(config.MODELS_DIR) / "final_candidate"
    reports_dir = Path(config.REPORTS_DIR) / "final_candidate"

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("\n1. Loading real dataset...")

    path = Path(data_path) if data_path else config.DEFAULT_DATA_PATH
    raw = data_loader.load_raw_csv(path)

    print("2. Cleaning data and creating features...")

    X_raw, y, cleaning = data_loader.clean_dataset(raw)
    X_frame = to_model_frame(X_raw)

    if len(X_frame) < 50:
        raise ValueError("Need at least 50 usable rows.")

    # Reproduce the original untouched 80/20 split.
    X_train, X_test, y_train, y_test = train_test_split(
        X_frame,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )

    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    schema = build_schema(X_train)

    print(f"Training rows: {len(X_train)}")
    print(f"Test rows: {len(X_test)}")
    print(f"Training fraud rate: {y_train.mean():.2%}")
    print(f"Test fraud rate: {y_test.mean():.2%}")

    print("\n3. Training Complete Hybrid model...")
    print("Sampling: Random Oversampling")
    print(f"Threshold: {threshold}")

    model = HybridFraudEnsemble(
        n_folds=config.N_FOLDS,
        threshold=threshold,
        rf_trees=config.RF_TREES,
        if_trees=config.IF_TREES,
        n_clusters=config.N_CLUSTERS,
        seed=config.RANDOM_STATE,
        sampling_method="random",
    )

    model.fit(X_train, y_train.to_numpy(dtype=int))

    print("\n4. Evaluating on the untouched test set...")

    metrics, predictions = evaluate_on_test(
        model,
        X_test,
        y_test.to_numpy(dtype=int),
    )

    table = metrics_table(metrics)
    importance = model.feature_importance()

    class_dist = {
        "Genuine": int((y == 0).sum()),
        "Fraud": int((y == 1).sum()),
    }

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data_source": f"CSV file: {path.name}",
        "synthetic_data": False,
        "cleaning": cleaning,
        "class_distribution": class_dist,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "fraud_rate_train": float(y_train.mean()),
        "fraud_rate_test": float(y_test.mean()),
        "threshold": model.threshold_,
        "threshold_source": model.threshold_source_,
        "sampling_method": "random",
        "architecture": "Complete Hybrid",
        "component_thresholds": model.component_thresholds_,
        "n_folds_used": model.n_folds_used_,
        "meta_learner_coefficients": model.meta_coefficients(),
        "cv_roc_auc": model.cv_roc_auc_,
        "metrics": metrics,
        "settings": {
            "random_state": config.RANDOM_STATE,
            "test_size": config.TEST_SIZE,
            "rf_trees": config.RF_TREES,
            "if_trees": config.IF_TREES,
            "n_clusters": config.N_CLUSTERS,
            "sampling_method": "random",
            "threshold": threshold,
        },
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }

    print("\n5. Saving final candidate artifacts...")

    joblib.dump(model, models_dir / config.MODEL_FILENAME)

    (models_dir / config.METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    (models_dir / config.SCHEMA_FILENAME).write_text(
        json.dumps(schema, indent=2),
        encoding="utf-8",
    )

    predictions.to_csv(
        reports_dir / config.TEST_PREDICTIONS_FILENAME,
        index=False,
    )

    importance.to_csv(
        reports_dir / config.FEATURE_IMPORTANCE_FILENAME,
        index=False,
    )

    (reports_dir / config.REPORT_FILENAME).write_text(
        build_markdown_report(metadata),
        encoding="utf-8",
    )

    save_static_figures(
        reports_dir / "figures",
        class_dist,
        metrics,
        predictions,
        table,
        importance,
    )

    print("\nFINAL TEST RESULTS")
    print(table.round(4).to_string(index=False))

    print(f"\nModel saved in: {models_dir}")
    print(f"Reports saved in: {reports_dir}")
    print("\nFinal evaluation completed.")

    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="Final evaluation with Random Oversampling."
    )

    parser.add_argument(
        "--data",
        help="Path to the original real dataset.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.15,
        help="Fixed classification threshold (default: 0.15).",
    )

    args = parser.parse_args()

    run_final_evaluation(
        data_path=args.data,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
