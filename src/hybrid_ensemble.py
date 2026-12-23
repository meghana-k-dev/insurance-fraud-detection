
"""Hybrid ensemble: 4 base models -> 4 meta-features -> Logistic Regression."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import config
from src.preprocessing import build_preprocessor
from src.supervised_models import (
    apply_resampling,
    make_decision_tree,
    make_random_forest,
)
from src.unsupervised_models import AnomalyScorer, ClusterRiskModel


META_FEATURES = [
    "rf_probability",
    "dt_probability",
    "isolation_forest_score",
    "kmeans_cluster_risk",
]


def pick_threshold(y_true, scores) -> float:
    """Select threshold with best F1 on training OOF predictions."""

    y_true = np.asarray(y_true)
    best_t, best_key = 0.5, (-1.0, 0.0)

    for t in np.arange(0.05, 0.96, 0.01):
        f1 = f1_score(
            y_true,
            (scores >= t).astype(int),
            zero_division=0,
        )
        key = (round(f1, 10), -abs(t - 0.5))

        if key > best_key:
            best_key, best_t = key, float(round(t, 2))

    return best_t


class BaseModelBundle:
    """Preprocessor and four base models fitted on one training set."""

    def __init__(
        self,
        rf_trees=config.RF_TREES,
        if_trees=config.IF_TREES,
        n_clusters=config.N_CLUSTERS,
        seed=config.RANDOM_STATE,
        sampling_method="smote",
    ):
        self.rf_trees = rf_trees
        self.if_trees = if_trees
        self.n_clusters = n_clusters
        self.seed = seed
        self.sampling_method = sampling_method

        if sampling_method not in {"none", "smote", "random"}:
            raise ValueError(
                "sampling_method must be none, smote, or random."
            )

    def fit(self, X_frame: pd.DataFrame, y: np.ndarray):
        y = np.asarray(y).astype(int)

        # Fit preprocessing using training data only.
        self.preprocessor_ = build_preprocessor().fit(X_frame)
        Xp = self.preprocessor_.transform(X_frame)

        # Resample supervised-model training data only.
        Xs, ys = apply_resampling(
            Xp,
            y,
            method=self.sampling_method,
            seed=self.seed,
        )

        self.rf_ = make_random_forest(
            self.rf_trees, self.seed
        ).fit(Xs, ys)

        self.dt_ = make_decision_tree(
            self.seed
        ).fit(Xs, ys)

        # Unsupervised models use real training rows.
        self.anomaly_ = AnomalyScorer(
            self.if_trees, self.seed
        ).fit(Xp)

        self.cluster_ = ClusterRiskModel(
            self.n_clusters, seed=self.seed
        ).fit(Xp, y)

        self.feature_names_ = list(
            self.preprocessor_.get_feature_names_out()
        )

        return self

    def meta_features(self, X_frame: pd.DataFrame) -> np.ndarray:
        Xp = self.preprocessor_.transform(X_frame)

        return np.column_stack([
            self.rf_.predict_proba(Xp)[:, 1],
            self.dt_.predict_proba(Xp)[:, 1],
            self.anomaly_.score(Xp),
            self.cluster_.score(Xp),
        ])


class HybridFraudEnsemble:
    """Stacking ensemble with a Logistic Regression meta-learner."""

    def __init__(
        self,
        n_folds=config.N_FOLDS,
        threshold=config.FIXED_THRESHOLD,
        rf_trees=config.RF_TREES,
        if_trees=config.IF_TREES,
        n_clusters=config.N_CLUSTERS,
        seed=config.RANDOM_STATE,
        sampling_method="smote",
    ):
        self.n_folds = n_folds
        self.threshold = threshold
        self.rf_trees = rf_trees
        self.if_trees = if_trees
        self.n_clusters = n_clusters
        self.seed = seed
        self.sampling_method = sampling_method

    def _new_bundle(self):
        return BaseModelBundle(
            self.rf_trees,
            self.if_trees,
            self.n_clusters,
            self.seed,
            self.sampling_method,
        )

    def fit(self, X_frame: pd.DataFrame, y, progress=None):
        X_frame = X_frame.reset_index(drop=True)
        y = np.asarray(y).astype(int)

        minority = int(np.bincount(y, minlength=2).min())

        if minority < 2:
            raise ValueError(
                "Need at least 2 claims of each class in training data."
            )

        k = max(2, min(self.n_folds, minority))
        say = progress or (lambda frac, msg: None)

        # 1. Generate out-of-fold meta-features.
        oof = np.zeros((len(y), len(META_FEATURES)))

        skf = StratifiedKFold(
            n_splits=k,
            shuffle=True,
            random_state=self.seed,
        )

        for i, (tr, va) in enumerate(
            skf.split(X_frame, y), start=1
        ):
            say(
                0.15 + 0.55 * (i - 1) / k,
                f"Cross-validation fold {i}/{k}: fitting base models",
            )

            bundle = self._new_bundle().fit(
                X_frame.iloc[tr], y[tr]
            )

            oof[va] = bundle.meta_features(
                X_frame.iloc[va]
            )

        self.oof_meta_features_ = oof
        self.oof_labels_ = y

        # 2. Train the meta-learner.
        say(0.72, "Training Logistic Regression meta-learner")

        self.meta_learner_ = LogisticRegression(
            max_iter=1000,
            random_state=self.seed,
        ).fit(oof, y)

        # 3. Estimate threshold from training OOF predictions.
        inner = StratifiedKFold(
            n_splits=k,
            shuffle=True,
            random_state=self.seed + 1,
        )

        meta_oof = cross_val_predict(
            LogisticRegression(
                max_iter=1000,
                random_state=self.seed,
            ),
            oof,
            y,
            cv=inner,
            method="predict_proba",
        )[:, 1]

        self.threshold_ = (
            float(self.threshold)
            if self.threshold is not None
            else pick_threshold(y, meta_oof)
        )

        self.threshold_source_ = (
            "fixed (user-configured)"
            if self.threshold is not None
            else "best F1 on training out-of-fold predictions"
        )

        self.component_thresholds_ = {
            name: pick_threshold(y, oof[:, j])
            for j, name in enumerate(META_FEATURES)
        }

        self.cv_roc_auc_ = {
            name: float(roc_auc_score(y, oof[:, j]))
            for j, name in enumerate(META_FEATURES)
        }

        self.cv_roc_auc_["hybrid"] = float(
            roc_auc_score(y, meta_oof)
        )

        # 4. Fit final base models on complete training data.
        say(0.85, "Fitting final base models")

        self.final_ = self._new_bundle().fit(X_frame, y)

        self.n_folds_used_ = k
        say(0.95, "Hybrid model fitted")

        return self

    def predict_components(self, X_frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            self.final_.meta_features(X_frame),
            columns=META_FEATURES,
        )

    def predict_proba(self, X_frame: pd.DataFrame) -> np.ndarray:
        comps = self.predict_components(X_frame)

        return self.meta_learner_.predict_proba(
            comps.values
        )[:, 1]

    def predict(
        self,
        X_frame: pd.DataFrame,
        threshold: float | None = None,
    ) -> np.ndarray:
        t = self.threshold_ if threshold is None else threshold

        return (
            self.predict_proba(X_frame) >= t
        ).astype(int)

    def meta_coefficients(self) -> dict:
        coefs = self.meta_learner_.coef_[0]

        return {
            n: float(c)
            for n, c in zip(META_FEATURES, coefs)
        } | {
            "intercept": float(self.meta_learner_.intercept_[0])
        }

    def feature_importance(self) -> pd.DataFrame:
        names = self.final_.feature_names_
        imp = self.final_.rf_.feature_importances_

        cat_cols = sorted(
            config.MODEL_CATEGORICAL,
            key=len,
            reverse=True,
        )

        totals = {}

        for name, value in zip(names, imp):
            base = name.split("__", 1)[1]

            if name.startswith("cat__"):
                base = next(
                    (
                        c for c in cat_cols
                        if base.startswith(c + "_")
                    ),
                    base,
                )

            totals[base] = totals.get(base, 0.0) + float(value)

        out = pd.DataFrame({
            "feature": list(totals),
            "importance": list(totals.values()),
        })

        return out.sort_values(
            "importance",
            ascending=False,
        ).reset_index(drop=True)
