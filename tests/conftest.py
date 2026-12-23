"""Shared fixtures: one small model trained once on SYNTHETIC data in a temp folder."""
import pytest

import config
from src.predict import load_artifacts
from src.synthetic_data import generate_synthetic_claims
from src.train import run_training


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    models, reports = root / "models", root / "reports"
    meta = run_training(use_synthetic=True, models_dir=models, reports_dir=reports,
                        n_folds=3, rf_trees=40, if_trees=40, n_clusters=4,
                        progress=lambda f, m: None)
    return {"models": models, "reports": reports, "meta": meta,
            "artifacts": load_artifacts(models)}


@pytest.fixture()
def valid_claim():
    """A complete, plausible claim using exactly the categories of the real dataset."""
    return {
        "week_of_month": 3, "week_of_month_claimed": 3, "age": 40, "deductible": 400, "driver_rating": 2,
        "month": "Mar", "day_of_week": "Wednesday", "make": "Honda", "accident_area": "Urban",
        "day_of_week_claimed": "Thursday", "month_claimed": "Mar", "sex": "Male",
        "marital_status": "Married", "fault": "Policy Holder", "policy_type": "Sedan - Collision",
        "vehicle_category": "Sedan", "base_policy": "Collision", "vehicle_price": "20000 to 29000",
        "days_policy_accident": "more than 30", "days_policy_claim": "more than 30",
        "past_number_of_claims": "none", "age_of_vehicle": "5 years", "age_of_policy_holder": "36 to 40",
        "police_report_filed": "No", "witness_present": "No", "agent_type": "External",
        "number_of_supplements": "none", "address_change_claim": "no change", "number_of_cars": "1 vehicle",
    }


@pytest.fixture()
def raw_synthetic():
    return generate_synthetic_claims(600, seed=1)
