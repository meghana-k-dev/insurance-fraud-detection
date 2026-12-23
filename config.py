
"""Central configuration for the Insurance Fraud Detection project.

Dataset: fraud_oracle.csv
Target: FraudFound_P (1 = fraud, 0 = genuine)
"""

from pathlib import Path


# =========================================================
# PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DEFAULT_DATA_PATH = DATA_DIR / "fraud_oracle.csv"
SYNTHETIC_DATA_PATH = DATA_DIR / "synthetic_demo_claims.csv"


# =========================================================
# OUTPUT FILES
# =========================================================

MODEL_FILENAME = "hybrid_model.joblib"
METADATA_FILENAME = "metadata.json"
SCHEMA_FILENAME = "feature_schema.json"
TEST_PREDICTIONS_FILENAME = "test_predictions.csv"
FEATURE_IMPORTANCE_FILENAME = "feature_importance.csv"
REPORT_FILENAME = "evaluation_report.md"
HISTORY_PATH = REPORTS_DIR / "prediction_history.csv"


# =========================================================
# EXPERIMENT SETTINGS
# =========================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20
N_FOLDS = 5

N_CLUSTERS = 8
CLUSTER_SMOOTHING = 10

RF_TREES = 300
IF_TREES = 200


# =========================================================
# CLASSIFICATION THRESHOLD
# =========================================================

# None:
# Automatically select the threshold using training validation.
#
# A number between 0 and 1:
# Use a fixed threshold.

FIXED_THRESHOLD = None


# =========================================================
# DATASET CONFIGURATION
# =========================================================

TARGET_COL = "fraud_reported"

POSITIVE_LABELS = {
    "y", "yes", "true", "1", "fraud", "fraudulent"
}

NEGATIVE_LABELS = {
    "n", "no", "false", "0", "genuine", "legit", "legitimate"
}


# =========================================================
# COLUMN RENAMING
# =========================================================

# Original CSV header (lowercase) -> standardized column name.

COLUMN_RENAMES = {
    "weekofmonth": "week_of_month",
    "dayofweek": "day_of_week",
    "accidentarea": "accident_area",
    "dayofweekclaimed": "day_of_week_claimed",
    "monthclaimed": "month_claimed",
    "weekofmonthclaimed": "week_of_month_claimed",
    "maritalstatus": "marital_status",
    "policytype": "policy_type",
    "vehiclecategory": "vehicle_category",
    "vehicleprice": "vehicle_price",
    "fraudfound_p": "fraud_reported",
    "policynumber": "policy_number",
    "repnumber": "rep_number",
    "driverrating": "driver_rating",
    "pastnumberofclaims": "past_number_of_claims",
    "ageofvehicle": "age_of_vehicle",
    "ageofpolicyholder": "age_of_policy_holder",
    "policereportfiled": "police_report_filed",
    "witnesspresent": "witness_present",
    "agenttype": "agent_type",
    "numberofsuppliments": "number_of_supplements",
    "addresschange_claim": "address_change_claim",
    "numberofcars": "number_of_cars",
    "basepolicy": "base_policy",
}


# =========================================================
# EXCLUDED COLUMNS
# =========================================================

# These columns are not used as model inputs.
#
# policy_number: claim/policy identifier.
# rep_number: representative identifier.
# year: restricted historical period (1994-1996).

EXCLUDED_COLUMNS = [
    "policy_number",
    "rep_number",
    "year",
]


# =========================================================
# RAW NUMERICAL FEATURES
# =========================================================

RAW_NUMERIC = [
    "week_of_month",
    "week_of_month_claimed",
    "age",
    "deductible",
    "driver_rating",
]


# =========================================================
# RAW CATEGORICAL FEATURES
# =========================================================

RAW_CATEGORICAL = [
    "month",
    "day_of_week",
    "make",
    "accident_area",
    "day_of_week_claimed",
    "month_claimed",
    "sex",
    "marital_status",
    "fault",
    "policy_type",
    "vehicle_category",
    "base_policy",
    "vehicle_price",
    "days_policy_accident",
    "days_policy_claim",
    "past_number_of_claims",
    "age_of_vehicle",
    "age_of_policy_holder",
    "police_report_filed",
    "witness_present",
    "agent_type",
    "number_of_supplements",
    "address_change_claim",
    "number_of_cars",
]


# =========================================================
# ENGINEERED NUMERICAL FEATURES
# =========================================================

DERIVED_NUMERIC = [
    "vehicle_price_mid",
    "vehicle_age_years",
    "policy_holder_age_mid",
    "days_policy_accident_ord",
    "days_policy_claim_ord",
    "past_number_of_claims_ord",
    "number_of_supplements_ord",
    "address_change_claim_ord",
    "number_of_cars_ord",
    "claim_delay_months",
    "accident_on_weekend",
    "claim_on_weekend",
    "deductible_to_price_ratio",
]


# =========================================================
# FINAL MODEL FEATURES
# =========================================================

MODEL_NUMERIC = RAW_NUMERIC + DERIVED_NUMERIC

MODEL_CATEGORICAL = RAW_CATEGORICAL

MODEL_FEATURES = MODEL_NUMERIC + MODEL_CATEGORICAL


# =========================================================
# ORDERED CATEGORIES
# =========================================================

MONTHS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]

WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


# =========================================================
# MIDPOINT MAPPINGS
# =========================================================

# Representative numerical values for categorical bands.
# These are estimates, not actual claim measurements.

MIDPOINT_MAPS = {

    "vehicle_price": {
        "less than 20000": 15000,
        "20000 to 29000": 25000,
        "30000 to 39000": 35000,
        "40000 to 59000": 50000,
        "60000 to 69000": 65000,
        "more than 69000": 80000,
    },

    "age_of_vehicle": {
        "new": 0,
        "2 years": 2,
        "3 years": 3,
        "4 years": 4,
        "5 years": 5,
        "6 years": 6,
        "7 years": 7,
        "more than 7": 8,
    },

    "age_of_policy_holder": {
        "16 to 17": 16.5,
        "18 to 20": 19,
        "21 to 25": 23,
        "26 to 30": 28,
        "31 to 35": 33,
        "36 to 40": 38,
        "41 to 50": 45.5,
        "51 to 65": 58,
        "over 65": 70,
    },
}


# =========================================================
# ORDINAL MAPPINGS
# =========================================================

# Higher values represent higher positions in the ordered categories.
# Preserve the actual category names found in the dataset.

ORDINAL_MAPS = {

    "days_policy_accident": {
        "none": 0,
        "1 to 7": 1,
        "8 to 15": 2,
        "15 to 30": 3,
        "more than 30": 4,
    },

    "days_policy_claim": {
        "none": 0,
        "8 to 15": 2,
        "15 to 30": 3,
        "more than 30": 4,
    },

    "past_number_of_claims": {
        "none": 0,
        "1": 1,
        "2 to 4": 2,
        "more than 4": 3,
    },

    "number_of_supplements": {
        "none": 0,
        "1 to 2": 1,
        "3 to 5": 2,
        "more than 5": 3,
    },

    "address_change_claim": {
        "no change": 0,
        "under 6 months": 1,
        "1 year": 2,
        "2 to 3 years": 3,
        "4 to 8 years": 4,
    },

    "number_of_cars": {
        "1 vehicle": 1,
        "2 vehicles": 2,
        "3 to 4": 3,
        "5 to 8": 4,
        "more than 8": 5,
    },
}


# =========================================================
# WEB FORM CATEGORY ORDER
# =========================================================

CATEGORY_ORDER = {
    col: list(mapping.keys())
    for col, mapping in {
        **MIDPOINT_MAPS,
        **ORDINAL_MAPS,
    }.items()
}

CATEGORY_ORDER.update({
    "month": MONTHS,
    "month_claimed": MONTHS,
    "day_of_week": WEEKDAYS,
    "day_of_week_claimed": WEEKDAYS,
})


# =========================================================
# AGE CONSISTENCY CHECK
# =========================================================

AGE_BANDS = {
    "16 to 17": (16, 17),
    "18 to 20": (18, 20),
    "21 to 25": (21, 25),
    "26 to 30": (26, 30),
    "31 to 35": (31, 35),
    "36 to 40": (36, 40),
    "41 to 50": (41, 50),
    "51 to 65": (51, 65),
    "over 65": (66, 120),
}


# =========================================================
# INPUT VALIDATION RULES
# =========================================================

# Used during dataset cleaning and prediction-form validation.

VALIDATION_RULES = {
    "week_of_month": (1, 5),
    "week_of_month_claimed": (1, 5),
    "age": (16, 100),
    "deductible": (0, 10000),
    "driver_rating": (1, 4),
}

INTEGER_FIELDS = {
    "week_of_month",
    "week_of_month_claimed",
    "age",
    "driver_rating",
}


# =========================================================
# DISPLAY LABELS
# =========================================================

LABEL_FRAUD = "Potentially Fraudulent"
LABEL_GENUINE = "Likely Genuine"


# =========================================================
# CONFIGURATION VALIDATION
# =========================================================

def validate_configuration():
    """Check configuration consistency before model training."""

    if not 0 < TEST_SIZE < 1:
        raise ValueError("TEST_SIZE must be between 0 and 1.")

    if N_FOLDS < 2:
        raise ValueError("N_FOLDS must be at least 2.")

    if N_CLUSTERS < 1:
        raise ValueError("N_CLUSTERS must be positive.")

    if CLUSTER_SMOOTHING < 0:
        raise ValueError("CLUSTER_SMOOTHING cannot be negative.")

    if RF_TREES < 1 or IF_TREES < 1:
        raise ValueError("Number of trees must be positive.")

    if FIXED_THRESHOLD is not None:
        if not 0 <= FIXED_THRESHOLD <= 1:
            raise ValueError("FIXED_THRESHOLD must be between 0 and 1.")

    if POSITIVE_LABELS & NEGATIVE_LABELS:
        raise ValueError("Positive and negative target labels overlap.")

    if len(MODEL_FEATURES) != len(set(MODEL_FEATURES)):
        raise ValueError("Duplicate model features detected.")

    if MODEL_FEATURES != MODEL_NUMERIC + MODEL_CATEGORICAL:
        raise ValueError("MODEL_FEATURES order is inconsistent.")

    if not set(RAW_NUMERIC).issuperset(VALIDATION_RULES):
        raise ValueError("Validation rules contain unknown numerical columns.")

    if not set(RAW_NUMERIC).issuperset(INTEGER_FIELDS):
        raise ValueError("INTEGER_FIELDS contains unknown numerical columns.")

    if not set(RAW_CATEGORICAL).issuperset(MIDPOINT_MAPS):
        raise ValueError("MIDPOINT_MAPS contains unknown raw columns.")

    if not set(RAW_CATEGORICAL).issuperset(ORDINAL_MAPS):
        raise ValueError("ORDINAL_MAPS contains unknown raw columns.")

    expected_derived = set(DERIVED_NUMERIC)

    generated_derived = {
        *(f"{col}_ord" for col in ORDINAL_MAPS),
        "vehicle_price_mid",
        "vehicle_age_years",
        "policy_holder_age_mid",
        "claim_delay_months",
        "accident_on_weekend",
        "claim_on_weekend",
        "deductible_to_price_ratio",
    }

    if expected_derived != generated_derived:
        raise ValueError(
            "DERIVED_NUMERIC does not match the features generated "
            "by feature_engineering.py."
        )

    if len(MONTHS) != 12 or len(set(MONTHS)) != 12:
        raise ValueError("MONTHS must contain 12 unique values.")

    if len(WEEKDAYS) != 7 or len(set(WEEKDAYS)) != 7:
        raise ValueError("WEEKDAYS must contain 7 unique values.")


# Validate configuration when this module is imported.
validate_configuration()
