"""Tiny local prediction history for DEMONSTRATION only.

This is a plain CSV file on your computer. It is NOT a secure, tamper-proof
audit log. It stores no names or identifiers - only a few claim facts and the result.
"""
from datetime import datetime

import pandas as pd

import config

COLUMNS = ["timestamp", "policy_type", "fault", "vehicle_price",
           "fraud_probability_pct", "label", "threshold"]


def add_record(claim: dict, result: dict, path=None) -> None:
    path = path or config.HISTORY_PATH   # looked up at call time
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "policy_type": claim.get("policy_type"),
        "fault": claim.get("fault"),
        "vehicle_price": claim.get("vehicle_price"),
        "fraud_probability_pct": round(result["fraud_probability"] * 100, 1),
        "label": result["label"],
        "threshold": result["threshold"],
    }
    df = pd.concat([load_history(path), pd.DataFrame([row])], ignore_index=True).tail(200)
    df.to_csv(path, index=False)


def load_history(path=None) -> pd.DataFrame:
    path = path or config.HISTORY_PATH
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=COLUMNS)


def clear_history(path=None) -> None:
    path = path or config.HISTORY_PATH
    if path.exists():
        path.unlink()
