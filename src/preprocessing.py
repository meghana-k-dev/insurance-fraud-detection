
"""Turn raw insurance claim rows into the exact frame and matrix expected by the models."""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from src.feature_engineering import engineer_features


# ---------------------------------------------------------
# MISSING VALUE CONFIGURATION
# ---------------------------------------------------------

# These tokens are treated as missing in categorical columns.
MISSING_TOKENS = {"", "?", "nan", "null", "n/a"}

# Add only categorical columns where "0" specifically means
# an unknown or missing value in your dataset.
#
# Example:
# ZERO_IS_MISSING_COLUMNS = {"YourColumnName"}
#
# Keep empty until you verify the affected columns.
ZERO_IS_MISSING_COLUMNS = set()


# ---------------------------------------------------------
# CONFIGURATION VALIDATION
# ---------------------------------------------------------

def validate_config():
    """Check that feature definitions in config.py are consistent."""

    required_attributes = [
        "RAW_NUMERIC",
        "RAW_CATEGORICAL",
        "MODEL_FEATURES",
        "MODEL_NUMERIC",
        "MODEL_CATEGORICAL",
    ]

    for attribute in required_attributes:
        if not hasattr(config, attribute):
            raise AttributeError(
                f"config.py is missing required setting: {attribute}"
            )

    raw_columns = list(config.RAW_NUMERIC) + list(config.RAW_CATEGORICAL)
    model_columns = list(config.MODEL_NUMERIC) + list(config.MODEL_CATEGORICAL)

    if len(raw_columns) != len(set(raw_columns)):
        raise ValueError("Duplicate columns found in RAW_NUMERIC / RAW_CATEGORICAL.")

    if len(model_columns) != len(set(model_columns)):
        raise ValueError("Duplicate columns found in MODEL_NUMERIC / MODEL_CATEGORICAL.")

    if set(model_columns) != set(config.MODEL_FEATURES):
        raise ValueError(
            "MODEL_FEATURES must contain exactly the columns in "
            "MODEL_NUMERIC and MODEL_CATEGORICAL."
        )


# ---------------------------------------------------------
# CATEGORY CLEANING
# ---------------------------------------------------------

def _clean_category(value, column_name=None):
    """
    Clean one categorical value.

    Empty strings, '?', 'nan', 'null' and 'n/a' become NaN.

    The value '0' is treated as missing only for columns
    explicitly listed in ZERO_IS_MISSING_COLUMNS.
    """

    if value is None or pd.isna(value):
        return np.nan

    text = str(value).strip()

    if text.lower() in MISSING_TOKENS:
        return np.nan

    if (
        text == "0"
        and column_name in ZERO_IS_MISSING_COLUMNS
    ):
        return np.nan

    return text


# ---------------------------------------------------------
# RAW DATA VALIDATION
# ---------------------------------------------------------

def validate_input(raw: pd.DataFrame):
    """Validate the raw insurance claim DataFrame."""

    if not isinstance(raw, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if raw.empty:
        raise ValueError("Input dataset is empty.")

    if raw.columns.duplicated().any():
        duplicates = raw.columns[raw.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate input columns found: {duplicates}")


# ---------------------------------------------------------
# RAW DATA -> MODEL FRAME
# ---------------------------------------------------------

def to_model_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Convert raw insurance claim data into the exact model feature frame.

    Steps:
        1. Validate input.
        2. Add missing raw columns.
        3. Convert numerical columns.
        4. Clean categorical columns.
        5. Generate engineered features.
        6. Select model features in fixed order.
        7. Enforce expected data types.

    This function must be used identically during training
    and prediction.
    """

    validate_config()
    validate_input(raw)

    df = raw.copy()

    # Add missing numerical columns and convert their values.
    for col in config.RAW_NUMERIC:
        if col not in df.columns:
            df[col] = np.nan
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Add missing categorical columns and clean their values.
    for col in config.RAW_CATEGORICAL:
        if col not in df.columns:
            df[col] = np.nan

        df[col] = df[col].map(
            lambda value: _clean_category(value, col)
        ).astype("object")

    # Generate engineered features.
    df = engineer_features(df)

    if not isinstance(df, pd.DataFrame):
        raise TypeError("engineer_features() must return a pandas DataFrame.")

    # Check that all expected model features were generated.
    missing_features = [
        col for col in config.MODEL_FEATURES
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            "Feature engineering did not produce these required features: "
            f"{missing_features}"
        )

    # Select features in the exact configured order.
    frame = df[config.MODEL_FEATURES].copy()

    # Ensure numerical features have numerical data types.
    for col in config.MODEL_NUMERIC:
        frame[col] = pd.to_numeric(
            frame[col], errors="coerce"
        ).astype(float)

    # Ensure categorical features have object data types.
    for col in config.MODEL_CATEGORICAL:
        frame[col] = frame[col].astype("object")

    # Check that no unexpected infinity values remain.
    frame.replace([np.inf, -np.inf], np.nan, inplace=True)

    return frame.reset_index(drop=True)


# ---------------------------------------------------------
# PREPROCESSING PIPELINE
# ---------------------------------------------------------

def build_preprocessor() -> ColumnTransformer:
    """
    Create an unfitted preprocessing pipeline.

    Numerical features:
        1. Median imputation.
        2. Standard scaling.

    Categorical features:
        1. Replace missing values with UNKNOWN.
        2. One-hot encoding.

    IMPORTANT:
        Fit this preprocessor on training data only.
        Never fit it on the test dataset.
    """

    validate_config()

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        (
            "scaler",
            StandardScaler()
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="UNKNOWN"
            )
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        ),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                config.MODEL_NUMERIC
            ),
            (
                "categorical",
                categorical_pipeline,
                config.MODEL_CATEGORICAL
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return preprocessor


# ---------------------------------------------------------
# FEATURE SCHEMA GENERATION
# ---------------------------------------------------------

def build_schema(train_frame: pd.DataFrame) -> dict:
    """
    Generate the prediction-form schema using training data only.

    Stores:
        - Model feature names.
        - Numerical minimum, maximum and median.
        - Available categorical values.

    The input should be the raw training DataFrame,
    not the transformed model matrix.
    """

    validate_config()
    validate_input(train_frame)

    numeric = {}

    for col in config.RAW_NUMERIC:

        if col in train_frame.columns:
            values = pd.to_numeric(
                train_frame[col], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan).dropna()
        else:
            values = pd.Series(dtype=float)

        numeric[col] = {
            "min": float(values.min()) if not values.empty else 0.0,
            "max": float(values.max()) if not values.empty else 0.0,
            "median": float(values.median()) if not values.empty else 0.0,
        }

    categorical = {}

    for col in config.RAW_CATEGORICAL:

        if col in train_frame.columns:
            values = train_frame[col].map(
                lambda value: _clean_category(value, col)
            )

            categories = sorted(
                values.dropna().astype(str).unique().tolist()
            )

            if values.isna().any() and "UNKNOWN" not in categories:
                categories.append("UNKNOWN")

        else:
            categories = ["UNKNOWN"]

        categorical[col] = categories

    return {
        "model_features": list(config.MODEL_FEATURES),
        "numeric": numeric,
        "categorical": categorical,
    }
