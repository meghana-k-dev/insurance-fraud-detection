import pytest

import config
from src.predict import (ClaimValidationError, ModelNotTrainedError, load_artifacts,
                         predict_claim, validate_claim)


def test_single_claim_prediction(trained, valid_claim):
    r = predict_claim(valid_claim, trained["artifacts"])
    assert 0.0 <= r["fraud_probability"] <= 1.0
    expected = config.LABEL_FRAUD if r["fraud_probability"] >= r["threshold"] else config.LABEL_GENUINE
    assert r["label"] == expected and r["predicted_class"] in (0, 1)
    assert set(r["scores"]) == {"rf_probability", "dt_probability",
                                "isolation_forest_score", "kmeans_cluster_risk"}


def test_prediction_is_deterministic_and_independent_of_other_claims(trained, valid_claim):
    a = predict_claim(valid_claim, trained["artifacts"])
    b = predict_claim(dict(valid_claim), trained["artifacts"])
    assert a["fraud_probability"] == b["fraud_probability"]


def test_same_threshold_as_evaluation(trained, valid_claim):
    r = predict_claim(valid_claim, trained["artifacts"])
    assert r["threshold"] == trained["meta"]["threshold"]


def test_validation_rejects_bad_values(trained, valid_claim):
    bad = dict(valid_claim, age=-3, driver_rating=9, week_of_month=0)
    with pytest.raises(ClaimValidationError) as exc:
        predict_claim(bad, trained["artifacts"])
    text = " ".join(exc.value.errors)
    assert "age" in text and "driver_rating" in text and "week_of_month" in text


def test_inconsistent_values_give_warnings_not_errors(trained, valid_claim):
    claim = dict(valid_claim, age=25, age_of_policy_holder="51 to 65",
                 days_policy_accident="more than 30", days_policy_claim="8 to 15")
    r = predict_claim(claim, trained["artifacts"])
    text = " ".join(r["warnings"])
    assert "age band" in text and "Days between" in text


def test_missing_values_strict_vs_lenient(trained, valid_claim):
    claim = dict(valid_claim, witness_present=None, make="")
    with pytest.raises(ClaimValidationError):
        predict_claim(claim, trained["artifacts"], strict=True)
    r = predict_claim(claim, trained["artifacts"], strict=False)
    assert 0.0 <= r["fraud_probability"] <= 1.0 and r["warnings"]


def test_unknown_category_is_handled(trained, valid_claim):
    r = predict_claim(dict(valid_claim, make="Tesla"), trained["artifacts"])
    assert any("Tesla" in w for w in r["warnings"]) and 0 <= r["fraud_probability"] <= 1


def test_out_of_range_deductible_rejected_but_zero_ratio_safe(trained, valid_claim):
    errors, _ = validate_claim(dict(valid_claim, deductible=-5), trained["artifacts"]["schema"])
    assert any("deductible" in e for e in errors)
    r = predict_claim(dict(valid_claim, deductible=0), trained["artifacts"])   # ratio 0, no crash
    assert 0 <= r["fraud_probability"] <= 1


def test_model_not_trained_message(tmp_path):
    with pytest.raises(ModelNotTrainedError, match="No trained model"):
        load_artifacts(tmp_path)
