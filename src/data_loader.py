"""Loading, validating and cleaning the insurance claims CSV."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config


class DatasetError(ValueError):
    """Raised when the dataset is missing, malformed or has no usable target."""


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case column names, replace '-' and spaces by '_', fix known typos."""
    out = df.copy()
    cols = (
        out.columns.astype(str).str.strip().str.lower()
        .str.replace(r"[\s\-]+", "_", regex=True)
    )
    out.columns = [config.COLUMN_RENAMES.get(c, c) for c in cols]
    return out


def load_raw_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV file and normalise its column names."""
    path = Path(path)
    if not path.exists():
        raise DatasetError(
            f"Dataset not found: {path}\n"
            f"Download the CSV (see data/README.md) and save it as "
            f"'{config.DEFAULT_DATA_PATH.name}' inside the 'data' folder."
        )
    try:
        df = pd.read_csv(path, keep_default_na=False, na_values=[""])  # keeps text 'none' as text
    except Exception as exc:  # unreadable / not a CSV
        raise DatasetError(f"Could not read '{path.name}' as a CSV file: {exc}") from exc
    if df.empty:
        raise DatasetError(f"'{path.name}' is empty.")
    return normalize_columns(df)


def encode_target(series: pd.Series) -> pd.Series:
    """Convert Y/N (or yes/no/1/0/true/false) labels into 1 (fraud) / 0 (genuine).

    Missing labels stay missing (NaN) so the caller can drop them.
    """
    def convert(value):
        if pd.isna(value):
            return np.nan
        text = str(value).strip().lower()
        if text in config.POSITIVE_LABELS:
            return 1.0
        if text in config.NEGATIVE_LABELS:
            return 0.0
        raise DatasetError(
            f"Unrecognised value '{value}' in '{config.TARGET_COL}'. "
            "Expected Y/N, yes/no, true/false or 1/0."
        )

    return series.map(convert).astype(float)


def check_target(df: pd.DataFrame) -> None:
    if config.TARGET_COL not in df.columns:
        raise DatasetError(
            f"Target column '{config.TARGET_COL}' not found. "
            f"Columns present: {list(df.columns)[:15]}...\n"
            "Note: this project expects the fraud_oracle.csv schema (target FraudFound_P) "
            "(see data/README.md)."
        )


def summarize_dataframe(df: pd.DataFrame) -> dict:
    """Quick facts for the UI (works on raw or normalised frames)."""
    df = normalize_columns(df)
    placeholders = {}   # '?' / '0' used as "unknown", and age = 0
    for col in df.columns:
        if col == "age":
            n = int((pd.to_numeric(df[col], errors="coerce") < config.VALIDATION_RULES["age"][0]).sum())
        elif df[col].dtype == object or str(df[col].dtype).startswith("str"):
            n = int(df[col].astype(str).str.strip().isin(["?", "0"]).sum())
        else:
            n = 0
        if n:
            placeholders[col] = n
    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "placeholder_values": placeholders,
        "duplicate_rows": int(df.duplicated().sum()),
        "has_target": config.TARGET_COL in df.columns,
        "class_distribution": None,
        "missing_required_columns": [
            c for c in config.RAW_NUMERIC + config.RAW_CATEGORICAL if c not in df.columns
        ],
    }
    if summary["has_target"]:
        try:
            y = encode_target(df[config.TARGET_COL]).dropna().astype(int)
            counts = y.value_counts().to_dict()
            summary["class_distribution"] = {
                "Genuine": int(counts.get(0, 0)), "Fraud": int(counts.get(1, 0)),
            }
        except DatasetError:
            summary["class_distribution"] = None
    return summary


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Return (raw feature frame, binary target, cleaning report).

    Steps: validate columns -> drop rows without label -> drop exact duplicates
    -> encode target -> keep only the model's raw columns (identifiers dropped)
    -> turn impossible negative values into missing values.
    Imputation itself happens later, inside the (fitted) pipeline.
    """
    df = normalize_columns(df)
    check_target(df)
    required = config.RAW_NUMERIC + config.RAW_CATEGORICAL
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DatasetError(f"Required columns missing from the dataset: {missing}")

    report = {"rows_in": int(len(df))}

    no_label = df[config.TARGET_COL].isna()
    report["rows_without_label_dropped"] = int(no_label.sum())
    df = df.loc[~no_label]

    # Duplicates are removed BEFORE splitting so a record can't be in both
    # the training and the test set.
    report["duplicate_rows_dropped"] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    y = encode_target(df[config.TARGET_COL]).astype(int)
    X = df[required].copy()

    for col in config.RAW_NUMERIC:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    invalid = 0     # impossible values (e.g. age 0 = "unknown") become missing, imputed later
    for col, (lo, hi) in config.VALIDATION_RULES.items():
        bad = (X[col] < lo) | (X[col] > hi)
        invalid += int(bad.sum())
        X.loc[bad, col] = np.nan
    report["invalid_values_set_missing"] = invalid

    report["rows_out"] = int(len(X))
    report["missing_values_remaining"] = int(X.isna().sum().sum())
    report["excluded_identifier_columns"] = [c for c in config.EXCLUDED_COLUMNS if c in df.columns]
    if y.nunique() < 2:
        raise DatasetError("The dataset contains only one class; need both fraud and genuine claims.")
    return X.reset_index(drop=True), y.reset_index(drop=True), report
