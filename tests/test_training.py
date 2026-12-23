import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config
from src.hybrid_ensemble import META_FEATURES
from src.preprocessing import build_preprocessor, to_model_frame
from src.unsupervised_models import AnomalyScorer, ClusterRiskModel


def test_training_creates_all_artifacts(trained):
    for f in [config.MODEL_FILENAME, config.METADATA_FILENAME, config.SCHEMA_FILENAME]:
        assert (trained["models"] / f).exists()
    for f in [config.TEST_PREDICTIONS_FILENAME, config.REPORT_FILENAME, config.FEATURE_IMPORTANCE_FILENAME]:
        assert (trained["reports"] / f).exists()
    assert (trained["reports"] / "figures" / "roc_curve.png").exists()
    meta = json.loads((trained["models"] / config.METADATA_FILENAME).read_text())
    assert meta["synthetic_data"] is True
    assert "SYNTHETIC" in (trained["reports"] / config.REPORT_FILENAME).read_text()


def test_split_sizes_and_stratification(trained):
    m = trained["meta"]
    total = m["cleaning"]["rows_out"]
    assert m["n_train"] + m["n_test"] == total
    assert abs(m["fraud_rate_train"] - m["fraud_rate_test"]) < 0.005   # stratified


def test_metrics_are_valid_numbers(trained):
    for name, m in trained["meta"]["metrics"].items():
        for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            assert 0.0 <= m[k] <= 1.0, (name, k)
        assert np.sum(m["confusion_matrix"]) == trained["meta"]["n_test"]


def test_hybrid_probabilities_and_labels(trained):
    model = trained["artifacts"]["model"]
    preds = pd.read_csv(trained["reports"] / config.TEST_PREDICTIONS_FILENAME)
    p = preds["hybrid_probability"].values
    assert ((p >= 0) & (p <= 1)).all()
    for name in META_FEATURES:
        assert preds[name].between(0, 1).all()


def test_out_of_fold_meta_features_are_not_in_sample():
    """The meta-learner must be trained on honest (out-of-fold) scores, not in-sample ones."""
    from src.data_loader import clean_dataset, normalize_columns
    from src.hybrid_ensemble import HybridFraudEnsemble
    from src.synthetic_data import generate_synthetic_claims
    X, y, _ = clean_dataset(normalize_columns(generate_synthetic_claims(1200, seed=3)))
    frame = to_model_frame(X)
    model = HybridFraudEnsemble(n_folds=3, rf_trees=40, if_trees=40, n_clusters=4).fit(frame, y.values)
    oof_auc = roc_auc_score(y, model.oof_meta_features_[:, 0])             # honest out-of-fold RF score
    in_sample_auc = roc_auc_score(y, model.predict_components(frame)["rf_probability"])  # RF scoring its own training rows
    assert in_sample_auc > 0.95            # a forest memorises its training data...
    assert oof_auc < in_sample_auc - 0.1   # ...so training the meta-learner on that would be leakage


def test_isolation_forest_score_independent_of_batch():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 6))
    scorer = AnomalyScorer(n_estimators=50).fit(X)
    batch = rng.normal(size=(20, 6)) * 2
    alone = np.array([scorer.score(batch[[i]])[0] for i in range(20)])
    together = scorer.score(batch)
    assert np.allclose(alone, together) and ((together >= 0) & (together <= 1)).all()


def test_cluster_risk_uses_only_given_labels():
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(0, 0.3, (100, 2)), rng.normal(5, 0.3, (100, 2))])
    y = np.array([0] * 100 + [1] * 90 + [0] * 10)
    m = ClusterRiskModel(n_clusters=2).fit(X, y)
    risks = m.score(np.array([[0, 0], [5, 5]]))
    assert risks[0] < 0.2 and risks[1] > 0.7


def test_save_load_consistency(trained):
    from src.data_loader import clean_dataset, normalize_columns
    from src.synthetic_data import generate_synthetic_claims
    model = trained["artifacts"]["model"]
    reloaded = joblib.load(trained["models"] / config.MODEL_FILENAME)
    X, _, _ = clean_dataset(normalize_columns(generate_synthetic_claims(60, seed=5)))
    frame = to_model_frame(X)
    assert np.allclose(model.predict_proba(frame), reloaded.predict_proba(frame))
    assert model.threshold_ == reloaded.threshold_ == trained["meta"]["threshold"]
