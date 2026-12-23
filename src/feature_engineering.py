"""Row-wise feature engineering.

These transformations look at ONE claim at a time and learn nothing from the
dataset, and they never touch the target column, so they cannot leak information.
This dataset has no claim amounts, so features are built from its banded
fields (price band, vehicle age, days since policy start, ...) and timing.
"""
import numpy as np
import pandas as pd

import config


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide, returning NaN (instead of inf/error) when the denominator is <= 0 or missing."""
    num = pd.to_numeric(numerator, errors="coerce").astype(float)
    den = pd.to_numeric(denominator, errors="coerce").astype(float)
    den = den.where(den > 0)
    return (num / den).replace([np.inf, -np.inf], np.nan)


def _map_band(series: pd.Series, mapping: dict) -> pd.Series:
    """Text band -> number (NaN if the band is missing or unknown)."""
    keys = series.astype("object").map(lambda v: str(v).strip().lower() if pd.notna(v) else None)
    return pd.to_numeric(keys.map(mapping), errors="coerce").astype(float)


def _position(series: pd.Series, order: list) -> pd.Series:
    """Position of each value in an ordered list (month number 0-11, weekday 0-6); NaN if unknown."""
    lookup = {str(v).lower(): i for i, v in enumerate(order)}
    keys = series.astype("object").map(lambda v: str(v).strip().lower() if pd.notna(v) else None)
    return pd.to_numeric(keys.map(lookup), errors="coerce").astype(float)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns (each only if its raw columns exist)."""
    out = df.copy()
    cols = out.columns

    for col, new in [("vehicle_price", "vehicle_price_mid"), ("age_of_vehicle", "vehicle_age_years"),
                     ("age_of_policy_holder", "policy_holder_age_mid")]:
        if col in cols:
            out[new] = _map_band(out[col], config.MIDPOINT_MAPS[col])

    for col, mapping in config.ORDINAL_MAPS.items():
        if col in cols:
            out[f"{col}_ord"] = _map_band(out[col], mapping)

    if "month" in cols and "month_claimed" in cols:
        # months between the accident and the claim (0 = same month; wraps over New Year)
        diff = _position(out["month_claimed"], config.MONTHS) - _position(out["month"], config.MONTHS)
        out["claim_delay_months"] = diff % 12

    for day_col, new in [("day_of_week", "accident_on_weekend"), ("day_of_week_claimed", "claim_on_weekend")]:
        if day_col in cols:
            pos = _position(out[day_col], config.WEEKDAYS)
            out[new] = (pos >= 5).astype(float).where(pos.notna())

    if "deductible" in cols and "vehicle_price_mid" in out:
        out["deductible_to_price_ratio"] = safe_divide(out["deductible"], out["vehicle_price_mid"])
    return out
