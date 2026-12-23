"""Training pipeline.  Run from the project folder:

    python -m src.train                     # uses data/fraud_oracle.csv
    python -m src.train --data path/to.csv
    python -m src.train --synthetic         # SYNTHETIC demo data (not real!)
    python -m src.train --threshold 0.4     # fixed threshold instead of automatic
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

import config
from src import data_loader
from src.evaluate import build_markdown_report, evaluate_on_test, metrics_table
from src.hybrid_ensemble import HybridFraudEnsemble
from src.preprocessing import build_schema, to_model_frame
from src.synthetic_data import generate_synthetic_claims
from src.visualizations import save_static_figures


def run_training(data_path=None, use_synthetic: bool = False,
                 models_dir=config.MODELS_DIR, reports_dir=config.REPORTS_DIR,
                 threshold=config.FIXED_THRESHOLD, n_folds=config.N_FOLDS,
                 rf_trees=config.RF_TREES, if_trees=config.IF_TREES,
                 n_clusters=config.N_CLUSTERS, save_figures: bool = True,
                 progress=None) -> dict:
    """Train, evaluate and save everything. Returns the metadata dictionary."""
    say = progress or (lambda frac, msg: print(f"[{frac:4.0%}] {msg}"))
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. load + clean
    say(0.02, "Loading dataset")
    if use_synthetic:
        raw = data_loader.normalize_columns(generate_synthetic_claims())
        source = "SYNTHETIC DEMO DATA (randomly generated - not real claims)"
    else:
        path = Path(data_path) if data_path else config.DEFAULT_DATA_PATH
        raw = data_loader.load_raw_csv(path)
        source = f"CSV file: {path.name}"
    say(0.06, "Cleaning data and creating features")
    X_raw, y, cleaning = data_loader.clean_dataset(raw)
    X_frame = to_model_frame(X_raw)
    if len(X_frame) < 50:
        raise data_loader.DatasetError("Need at least 50 usable rows to train and evaluate.")

    # ---- 2. stratified split BEFORE anything is fitted
    X_train, X_test, y_train, y_test = train_test_split(
        X_frame, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    X_train, X_test = X_train.reset_index(drop=True), X_test.reset_index(drop=True)
    y_train, y_test = y_train.reset_index(drop=True), y_test.reset_index(drop=True)
    schema = build_schema(X_train)

    # ---- 3. fit hybrid ensemble (training data only)
    say(0.10, "Training the hybrid ensemble (this can take a minute)")
    model = HybridFraudEnsemble(n_folds=n_folds, threshold=threshold, rf_trees=rf_trees,
                                if_trees=if_trees, n_clusters=n_clusters)
    model.fit(X_train, y_train.values, progress=say)

    # ---- 4. evaluate on the untouched test set
    say(0.96, "Evaluating on the test set")
    metrics, preds = evaluate_on_test(model, X_test, y_test.values)
    table = metrics_table(metrics)
    importance = model.feature_importance()
    class_dist = {"Genuine": int((y == 0).sum()), "Fraud": int((y == 1).sum())}

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data_source": source,
        "synthetic_data": bool(use_synthetic),
        "cleaning": cleaning,
        "class_distribution": class_dist,
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "fraud_rate_train": float(y_train.mean()), "fraud_rate_test": float(y_test.mean()),
        "threshold": model.threshold_, "threshold_source": model.threshold_source_,
        "component_thresholds": model.component_thresholds_,
        "n_folds_used": model.n_folds_used_,
        "meta_learner_coefficients": model.meta_coefficients(),
        "cv_roc_auc": model.cv_roc_auc_,
        "metrics": metrics,
        "settings": {"random_state": config.RANDOM_STATE, "test_size": config.TEST_SIZE,
                     "rf_trees": rf_trees, "if_trees": if_trees, "n_clusters": n_clusters},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }

    # ---- 5. save artifacts
    say(0.98, "Saving model and reports")
    joblib.dump(model, models_dir / config.MODEL_FILENAME)
    (models_dir / config.METADATA_FILENAME).write_text(json.dumps(metadata, indent=2))
    (models_dir / config.SCHEMA_FILENAME).write_text(json.dumps(schema, indent=2))
    preds.to_csv(reports_dir / config.TEST_PREDICTIONS_FILENAME, index=False)
    importance.to_csv(reports_dir / config.FEATURE_IMPORTANCE_FILENAME, index=False)
    (reports_dir / config.REPORT_FILENAME).write_text(build_markdown_report(metadata), encoding="utf-8")
    if save_figures:
        save_static_figures(reports_dir / "figures", class_dist, metrics, preds, table, importance)
    say(1.0, "Done")
    return metadata


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train the hybrid insurance-fraud model.")
    p.add_argument("--data", help="Path to the claims CSV (default: data/fraud_oracle.csv)")
    p.add_argument("--synthetic", action="store_true", help="Use SYNTHETIC demo data (not real!)")
    p.add_argument("--threshold", type=float, help="Fixed classification threshold (0-1)")
    args = p.parse_args(argv)
    if args.threshold is not None and not 0 < args.threshold < 1:
        p.error("--threshold must be between 0 and 1")
    try:
        meta = run_training(args.data, args.synthetic, threshold=args.threshold)
    except data_loader.DatasetError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    print("\n" + metrics_table(meta["metrics"]).round(3).to_string(index=False))
    if meta["synthetic_data"]:
        print("\nWARNING: trained on SYNTHETIC data - scores are meaningless for real fraud detection.")
    print(f"\nSaved to '{config.MODELS_DIR.name}/' and '{config.REPORTS_DIR.name}/'. "
          "Next: streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
