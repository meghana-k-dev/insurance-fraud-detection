"""Charts: Plotly for the web app, Matplotlib for the PNG files saved in reports/figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import roc_curve

import config
from src.evaluate import MODEL_LABELS
from src.hybrid_ensemble import META_FEATURES

RED, GREEN, BLUE = "#d62728", "#2ca02c", "#1f77b4"


def _roc_inputs(preds: pd.DataFrame):
    """(label, fpr, tpr) for every model in the saved test predictions."""
    for key in ["hybrid_probability"] + META_FEATURES:
        fpr, tpr, _ = roc_curve(preds["y_true"], preds[key])
        label = MODEL_LABELS["hybrid" if key == "hybrid_probability" else key]
        yield label, fpr, tpr


# ------------------------------------------------------------------ plotly
def class_distribution_fig(dist: dict) -> go.Figure:
    fig = go.Figure(go.Bar(x=list(dist), y=list(dist.values()),
                           marker_color=[GREEN if k == "Genuine" else RED for k in dist],
                           text=list(dist.values()), textposition="auto"))
    fig.update_layout(title="Class distribution", yaxis_title="Claims", height=350)
    return fig


def confusion_matrix_fig(cm, title="Confusion matrix (test set)") -> go.Figure:
    cm = np.asarray(cm)
    fig = go.Figure(go.Heatmap(
        z=cm, x=["Pred. Genuine", "Pred. Fraud"], y=["Actual Genuine", "Actual Fraud"],
        text=cm, texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=title, height=380)
    return fig


def roc_fig(preds: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for label, fpr, tpr in _roc_inputs(preds):
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=label,
                                 line=dict(width=4 if label == "Hybrid Ensemble" else 2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                             line=dict(dash="dash", color="grey")))
    fig.update_layout(title="ROC curves (test set)", xaxis_title="False positive rate",
                      yaxis_title="True positive rate", height=450)
    return fig


def comparison_fig(table: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for metric in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]:
        fig.add_trace(go.Bar(name=metric, x=table["Model"], y=table[metric]))
    fig.update_layout(barmode="group", title="Model comparison (test set)",
                      yaxis=dict(range=[0, 1], title="Score"), height=450)
    return fig


def feature_importance_fig(imp: pd.DataFrame, top: int = 15) -> go.Figure:
    d = imp.head(top).iloc[::-1]
    fig = go.Figure(go.Bar(x=d["importance"], y=d["feature"], orientation="h", marker_color=BLUE))
    fig.update_layout(title=f"Random Forest feature importance (top {top})", height=450)
    return fig


def gauge_fig(probability: float, threshold: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=probability * 100, number={"suffix": "%"},
        title={"text": "Fraud probability"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": RED if probability >= threshold else GREEN},
               "steps": [{"range": [0, threshold * 100], "color": "#e8f5e9"},
                         {"range": [threshold * 100, 100], "color": "#fdecea"}],
               "threshold": {"line": {"color": "black", "width": 3},
                             "thickness": 0.8, "value": threshold * 100}}))
    fig.update_layout(height=300, margin=dict(t=60, b=10))
    return fig


# -------------------------------------------------------------- matplotlib
def save_static_figures(out_dir: Path, class_dist: dict, metrics: dict,
                        preds: pd.DataFrame, table: pd.DataFrame, importance: pd.DataFrame) -> list[Path]:
    """Write PNG versions of the main charts (useful for the project report)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(list(class_dist), list(class_dist.values()),
           color=[GREEN if k == "Genuine" else RED for k in class_dist])
    ax.set_title("Class distribution"); ax.set_ylabel("Claims")
    files.append(_save(fig, out_dir / "class_distribution.png"))

    cm = np.asarray(metrics["hybrid"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, int(v), ha="center", va="center", fontsize=14,
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Pred. Genuine", "Pred. Fraud"])
    ax.set_yticks([0, 1], ["Actual Genuine", "Actual Fraud"])
    ax.set_title("Hybrid model - confusion matrix (test set)")
    files.append(_save(fig, out_dir / "confusion_matrix.png"))

    fig, ax = plt.subplots(figsize=(6, 5))
    for label, fpr, tpr in _roc_inputs(preds):
        ax.plot(fpr, tpr, label=label, linewidth=3 if label == "Hybrid Ensemble" else 1.5)
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random guess")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)"); ax.legend(fontsize=8)
    files.append(_save(fig, out_dir / "roc_curve.png"))

    fig, ax = plt.subplots(figsize=(9, 5))
    cols = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    width = 0.16
    for i, c in enumerate(cols):
        ax.bar(np.arange(len(table)) + i * width, table[c], width, label=c)
    ax.set_xticks(np.arange(len(table)) + 2 * width, table["Model"], rotation=20, ha="right")
    ax.set_ylim(0, 1); ax.set_title("Model comparison (test set)"); ax.legend(fontsize=8)
    files.append(_save(fig, out_dir / "model_comparison.png"))

    d = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(d["feature"], d["importance"], color=BLUE)
    ax.set_title("Random Forest feature importance (top 15)")
    files.append(_save(fig, out_dir / "feature_importance.png"))
    return files


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
