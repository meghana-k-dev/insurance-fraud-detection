
"""Metrics and the evaluation report. Every number comes from real model output."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config
from src.hybrid_ensemble import META_FEATURES

MODEL_LABELS = {
    "hybrid": "Hybrid Ensemble",
    "rf_probability": "Random Forest",
    "dt_probability": "Decision Tree",
    "isolation_forest_score": "Isolation Forest",
    "kmeans_cluster_risk": "K-Means (cluster risk)",
    "majority_class_baseline": "Majority-Class Baseline",
}


def compute_metrics(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)

    try:
        auc = float(roc_auc_score(y_true, scores))
    except ValueError:
        auc = float("nan")

    # Precision-Recall AUC (Average Precision)
    try:
        pr_auc = float(average_precision_score(y_true, scores))
    except ValueError:
        pr_auc = float("nan")

    # Confusion matrix layout:
    # [[True Negatives, False Positives],
    #  [False Negatives, True Positives]]
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # False Positive Rate = FP / (FP + TN)
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": auc,
        "pr_auc": pr_auc,
        "false_positive_rate": fpr,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true,
            pred,
            labels=[0, 1],
            target_names=["Genuine", "Fraud"],
            zero_division=0,
            output_dict=False,
        ),
    }


def evaluate_on_test(
    model,
    X_test_frame: pd.DataFrame,
    y_test,
) -> tuple[dict, pd.DataFrame]:
    """Score the untouched test set with the hybrid model and each base model."""
    comps = model.predict_components(X_test_frame)
    hybrid = model.meta_learner_.predict_proba(comps.values)[:, 1]

    metrics = {
        "hybrid": compute_metrics(y_test, hybrid, model.threshold_)
    }

    for name in META_FEATURES:
        metrics[name] = compute_metrics(
            y_test,
            comps[name],
            model.component_thresholds_[name],
        )

    # Baseline: predict every claim as genuine (class 0).
    # This provides a simple reference for an imbalanced dataset.
    baseline_scores = np.zeros(len(y_test), dtype=float)
    metrics["majority_class_baseline"] = compute_metrics(
        y_test,
        baseline_scores,
        threshold=0.5,
    )

    preds = comps.copy()
    preds.insert(0, "y_true", np.asarray(y_test).astype(int))
    preds["hybrid_probability"] = hybrid

    return metrics, preds


def metrics_table(metrics: dict) -> pd.DataFrame:
    rows = []

    model_order = ["hybrid"] + META_FEATURES

    # Include the baseline when available.
    if "majority_class_baseline" in metrics:
        model_order.append("majority_class_baseline")

    for key in model_order:
        if key not in metrics:
            continue

        m = metrics[key]

        rows.append({
            "Model": MODEL_LABELS[key],
            "Threshold": m["threshold"],
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1-score": m["f1"],
            "ROC-AUC": m["roc_auc"],
            "PR-AUC": m["pr_auc"],
            "FPR": m["false_positive_rate"],
        })

    return pd.DataFrame(rows)


def build_markdown_report(metadata: dict) -> str:
    """Plain-text report generated from the saved metadata."""
    m = metadata["metrics"]

    table = (
        metrics_table(m).round(3).to_markdown(index=False)
        if _has_tabulate()
        else metrics_table(m).round(3).to_string(index=False)
    )

    # Select the best actual model, excluding the baseline.
    actual_model_keys = ["hybrid"] + META_FEATURES

    actual_results = metrics_table({
        key: m[key] for key in actual_model_keys if key in m
    })

    best = actual_results.sort_values(
        "F1-score",
        ascending=False,
    ).iloc[0]

    hyb = m["hybrid"]

    tn, fp = hyb["confusion_matrix"][0]
    fn, tp = hyb["confusion_matrix"][1]

    fpr = hyb["false_positive_rate"]

    lines = [
        "# Insurance Fraud Detection - Evaluation Report",
        f"_Generated: {metadata['created_at']}_",
        "",
    ]

    if metadata.get("synthetic_data"):
        lines += [
            "> **WARNING: trained on SYNTHETIC DEMO DATA.** "
            "These numbers do not describe real-world performance.",
            "",
        ]

    lines += [
        "## Data",
        f"- Source: {metadata['data_source']}",
        f"- Rows after cleaning: {metadata['cleaning']['rows_out']} "
        f"(duplicates dropped: {metadata['cleaning']['duplicate_rows_dropped']})",
        f"- Train / test rows: {metadata['n_train']} / {metadata['n_test']} "
        "(stratified split)",
        f"- Fraud share (train / test): "
        f"{metadata['fraud_rate_train']:.1%} / "
        f"{metadata['fraud_rate_test']:.1%}",
        "",
        "## Test-set results (untouched test data)",
        f"Hybrid threshold: {metadata['threshold']} "
        f"({metadata['threshold_source']})",
        "",
        table,
        "",
        "## Hybrid model confusion matrix",
        f"True negatives: {tn}, false positives: {fp}, "
        f"false negatives: {fn}, true positives: {tp}",
        "",
        "## Hybrid model false-positive analysis",
        f"- False Positive Rate (FPR): {fpr:.3f} ({fpr:.1%})",
        f"- Genuine claims incorrectly flagged: {fp}",
        f"- Fraudulent claims missed: {fn}",
        "",
        "## Hybrid model classification report",
        "```",
        hyb["classification_report"],
        "```",
        "",
        "## Reading these results",
        f"- Highest F1-score among the tested models: **{best['Model']}** "
        f"({best['F1-score']:.3f}).",
        f"- Hybrid ROC-AUC: {hyb['roc_auc']:.3f}; "
        f"PR-AUC: {hyb['pr_auc']:.3f}.",
        f"- Hybrid false positive rate: {fpr:.1%}.",
        f"- Cross-validated (training) hybrid ROC-AUC: "
        f"{metadata['cv_roc_auc']['hybrid']:.3f}.",
        "- PR-AUC (Average Precision) evaluates precision and recall "
        "for the minority fraud class.",
        "- FPR measures the proportion of genuine claims incorrectly "
        "flagged as potentially fraudulent.",
        "- The majority-class baseline predicts every claim as genuine. "
        "It is included as a simple accuracy reference, not as a fraud "
        "detection model.",
        "- Accuracy alone is misleading when fraud is rare; compare "
        "Recall, Precision, F1, ROC-AUC, PR-AUC and FPR.",
        "- A single test split is a small sample; differences between "
        "models may be due to sampling variation.",
        "- Isolation Forest and K-Means provide anomaly or cluster-risk "
        "signals; unusual or high-risk-cluster claims are not necessarily fraudulent.",
        "- The output is a screening aid for investigators, not proof of fraud.",
    ]

    return "\n".join(lines)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
