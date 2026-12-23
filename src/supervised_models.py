
"""Supervised base models and class-imbalance handling methods.

Supported methods:
1. none      - Original class distribution.
2. smote     - Synthetic Minority Over-sampling Technique.
3. random    - Random Oversampling (duplicates real minority samples).
"""

import numpy as np

from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

import config


def make_random_forest(
    n_estimators: int = config.RF_TREES,
    seed: int = config.RANDOM_STATE
):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=12,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=seed,
    )


def make_decision_tree(seed: int = config.RANDOM_STATE):
    return DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=10,
        ccp_alpha=0.001,
        random_state=seed,
    )


def apply_resampling(
    X: np.ndarray,
    y: np.ndarray,
    method: str = "smote",
    seed: int = config.RANDOM_STATE,
):
    """Apply the selected resampling method to training data only."""

    y = np.asarray(y).astype(int)

    if method not in {"none", "smote", "random"}:
        raise ValueError(
            "Invalid resampling method. Choose: none, smote, random."
        )

    counts = np.bincount(y, minlength=2)
    minority = int(counts.min())

    if minority == 0:
        raise ValueError("Training data must contain both classes.")

    # Experiment A: No resampling.
    if method == "none":
        return X, y

    # No resampling needed if classes are already balanced.
    if counts[0] == counts[1]:
        return X, y

    # Experiment B: SMOTE.
    if method == "smote":
        if minority < 2:
            return X, y

        k = min(5, minority - 1)

        sampler = SMOTE(
            random_state=seed,
            k_neighbors=k,
        )

    # Experiment C: Random Oversampling.
    elif method == "random":
        sampler = RandomOverSampler(
            random_state=seed,
        )

    return sampler.fit_resample(X, y)


# Backward compatibility with existing project code.
def apply_smote(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = config.RANDOM_STATE
):
    """Apply the original SMOTE method."""
    return apply_resampling(X, y, method="smote", seed=seed)
