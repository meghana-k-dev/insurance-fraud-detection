from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from src import data_loader
from src.feature_engineering import engineer_features, safe_divide
from src.preprocessing import build_preprocessor, to_model_frame
from src.supervised_models import apply_smote


def test_column_normalisation(raw_synthetic):
    df = data_loader.normalize_columns(raw_synthetic)
    for c in ["week_of_month", "fraud_reported", "number_of_supplements", "address_change_claim",
              "days_policy_accident", "age_of_policy_holder"]:
        assert c in df.columns, c


def test_target_encoding_and_errors():
    y = data_loader.encode_target(pd.Series([1, 0, "Y", "no", None]))
    assert y.tolist()[:4] == [1, 0, 1, 0] and np.isnan(y.iloc[4])
    with pytest.raises(data_loader.DatasetError):
        data_loader.encode_target(pd.Series([1, "maybe"]))


def test_missing_target_and_columns(raw_synthetic):
    df = data_loader.normalize_columns(raw_synthetic)
    with pytest.raises(data_loader.DatasetError, match="Target column"):
        data_loader.clean_dataset(df.drop(columns=[config.TARGET_COL]))
    with pytest.raises(data_loader.DatasetError, match="Required columns"):
        data_loader.clean_dataset(df.drop(columns=["deductible"]))
    with pytest.raises(data_loader.DatasetError, match="not found"):
        data_loader.load_raw_csv("does_not_exist.csv")


def test_clean_dataset(raw_synthetic):
    df = data_loader.normalize_columns(raw_synthetic)
    df = pd.concat([df, df.iloc[:5]])                       # 5 duplicates
    X, y, report = data_loader.clean_dataset(df)
    assert report["duplicate_rows_dropped"] == 5
    assert report["invalid_values_set_missing"] >= 1         # synthetic data has age = 0 rows
    assert set(y.unique()) == {0, 1}
    for ident in config.EXCLUDED_COLUMNS:
        assert ident not in X.columns                        # identifiers are never features
    assert (X["age"].dropna() >= 16).all()                   # age 0 became missing, not a real age


def test_none_is_a_real_category_not_missing():
    frame = to_model_frame(pd.DataFrame([{"past_number_of_claims": "none", "day_of_week_claimed": "0"}]))
    assert frame["past_number_of_claims"].iloc[0] == "none"          # kept
    assert pd.isna(frame["day_of_week_claimed"].iloc[0])             # '0' placeholder -> missing
    assert frame["past_number_of_claims_ord"].iloc[0] == 0


def test_safe_divide_handles_zero_and_missing():
    out = safe_divide(pd.Series([10, 5, np.nan, 3]), pd.Series([2, 0, 4, np.nan]))
    assert out.iloc[0] == 5 and out.iloc[1:].isna().all()
    assert not np.isinf(out).any()


def test_feature_generation():
    df = pd.DataFrame([{
        "vehicle_price": "30000 to 39000", "age_of_vehicle": "more than 7", "age_of_policy_holder": "41 to 50",
        "days_policy_accident": "8 to 15", "number_of_cars": "3 to 4", "month": "Nov", "month_claimed": "Jan",
        "day_of_week": "Saturday", "day_of_week_claimed": "Monday", "deductible": 700}])
    out = engineer_features(df).iloc[0]
    assert out["vehicle_price_mid"] == 35000 and out["vehicle_age_years"] == 8
    assert out["policy_holder_age_mid"] == 45.5
    assert out["days_policy_accident_ord"] == 2 and out["number_of_cars_ord"] == 3
    assert out["claim_delay_months"] == 2                    # Nov -> Jan wraps over New Year
    assert out["accident_on_weekend"] == 1 and out["claim_on_weekend"] == 0
    assert out["deductible_to_price_ratio"] == pytest.approx(700 / 35000)


def test_model_frame_fixed_schema_and_robustness(raw_synthetic):
    X, _, _ = data_loader.clean_dataset(raw_synthetic)
    frame = to_model_frame(X)
    assert list(frame.columns) == config.MODEL_FEATURES
    odd = to_model_frame(pd.DataFrame([{"age": "abc", "make": "?", "deductible": 0}]))
    assert list(odd.columns) == config.MODEL_FEATURES and len(odd) == 1
    assert odd["make"].isna().iloc[0] and np.isnan(odd["deductible_to_price_ratio"].iloc[0])


def test_preprocessor_is_not_refitted_on_transform(raw_synthetic):
    X, _, _ = data_loader.clean_dataset(raw_synthetic)
    frame = to_model_frame(X)
    pre = build_preprocessor().fit(frame.iloc[:400])
    mean_before = pre.named_transformers_["num"]["scale"].mean_.copy()
    width = pre.transform(frame.iloc[:400]).shape[1]
    one = pre.transform(frame.iloc[[500]])                   # single new claim
    assert one.shape == (1, width)
    assert np.allclose(mean_before, pre.named_transformers_["num"]["scale"].mean_)


def test_unknown_category_is_ignored(raw_synthetic):
    X, _, _ = data_loader.clean_dataset(raw_synthetic)
    frame = to_model_frame(X)
    pre = build_preprocessor().fit(frame)
    new = frame.iloc[[0]].copy()
    new["make"] = "NeverSeenBefore"
    assert np.isfinite(pre.transform(new)).all()


def test_smote_balances_training_data_only():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = np.array([1] * 30 + [0] * 170)
    Xs, ys = apply_smote(X, y)
    assert (ys == 1).sum() == (ys == 0).sum() == 170
    X2, y2 = apply_smote(X[:50], np.array([1] + [0] * 49))   # tiny minority: unchanged, no crash
    assert len(y2) == 50


@pytest.mark.skipif(not config.DEFAULT_DATA_PATH.exists(), reason="real dataset not present")
def test_real_dataset_loads_and_cleans():
    raw = data_loader.load_raw_csv(config.DEFAULT_DATA_PATH)
    assert data_loader.summarize_dataframe(raw)["missing_required_columns"] == []
    X, y, report = data_loader.clean_dataset(raw)
    assert len(X) == 15420 and int(y.sum()) == 923
    assert report["invalid_values_set_missing"] == 320       # age = 0 placeholders
    assert list(to_model_frame(X).columns) == config.MODEL_FEATURES
