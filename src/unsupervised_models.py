"""Unsupervised base models: Isolation Forest (anomaly) and K-Means (cluster risk).

Both are fitted on the REAL (not SMOTE-generated) training rows:
synthetic SMOTE points would distort density/anomaly estimates and would make
the per-cluster fraud rates meaningless.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest

import config


class AnomalyScorer:
    """Isolation Forest whose output is a 0-1 anomaly score.

    The raw Isolation Forest score is converted to a 0-1 value using the
    empirical distribution of TRAINING scores (a percentile). Because the
    reference distribution is stored at fit time, the score of one claim never
    depends on which other claims are scored with it.
    Higher = more unusual compared with the training claims.
    NOTE: unusual does not mean fraudulent.
    """

    def __init__(self, n_estimators: int = config.IF_TREES, seed: int = config.RANDOM_STATE):
        self.n_estimators = n_estimators
        self.seed = seed

    def fit(self, X: np.ndarray):
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators, contamination="auto",
            random_state=self.seed, n_jobs=-1,
        ).fit(X)
        self.reference_ = np.sort(self._raw(X))
        return self

    def _raw(self, X: np.ndarray) -> np.ndarray:
        return -self.model_.score_samples(X)   # flip sign so larger = more anomalous

    def score(self, X: np.ndarray) -> np.ndarray:
        raw = self._raw(X)
        return np.searchsorted(self.reference_, raw, side="right") / len(self.reference_)


class ClusterRiskModel:
    """K-Means clustering + a fraud-risk value per cluster.

    Cluster risk = smoothed share of fraud among TRAINING claims in that cluster:
        (frauds + prior * m) / (cluster_size + m)
    where `prior` is the overall training fraud rate and m = smoothing strength
    (so tiny clusters are pulled towards the overall rate).
    Labels used here are always the training labels passed to fit().
    """

    def __init__(self, n_clusters: int = config.N_CLUSTERS,
                 smoothing: float = config.CLUSTER_SMOOTHING, seed: int = config.RANDOM_STATE):
        self.n_clusters = n_clusters
        self.smoothing = smoothing
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray):
        y = np.asarray(y).astype(int)
        k = max(1, min(self.n_clusters, len(X)))
        self.kmeans_ = KMeans(n_clusters=k, n_init=10, random_state=self.seed).fit(X)
        labels = self.kmeans_.labels_
        prior = float(y.mean())
        risk = np.full(k, prior)
        for c in range(k):
            members = labels == c
            n, frauds = int(members.sum()), int(y[members].sum())
            risk[c] = (frauds + prior * self.smoothing) / (n + self.smoothing)
        self.prior_ = prior
        self.cluster_risk_ = risk            # the cluster -> risk mapping
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.cluster_risk_[self.kmeans_.predict(X)]
