"""Loading the saved model and scoring a single claim."""
from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import pandas as pd
import sklearn

import config
from src.preprocessing import to_model_frame


class ModelNotTrainedError(RuntimeError):
    """Raised when no trained model is available on disk."""


class ClaimValidationError(ValueError):
    """Raised when the submitted claim has invalid values. `.errors` lists every problem."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def model_available(models_dir=config.MODELS_DIR) -> bool:
    models_dir = Path(models_dir)
    return (models_dir / config.MODEL_FILENAME).exists() and (models_dir / config.METADATA_FILENAME).exists()


def model_usable(models_dir=config.MODELS_DIR) -> bool:
    """True if a saved model exists AND can be loaded in this environment."""
    try:
        load_artifacts(models_dir)
        return True
    except ModelNotTrainedError:
        return False


def load_artifacts(models_dir=config.MODELS_DIR) -> dict:
    """Load model, metadata and schema saved by src.train."""
    models_dir = Path(models_dir)
    if not model_available(models_dir):
        raise ModelNotTrainedError(
            "No trained model found. Open 'Train and Evaluate Models' in the app "
            "or run:  python -m src.train")
    try:
        metadata = json.loads((models_dir / config.METADATA_FILENAME).read_text())
        trained_with = metadata.get("versions", {}).get("scikit-learn", "")
        if trained_with and trained_with.split(".")[:2] != sklearn.__version__.split(".")[:2]:
            raise ModelNotTrainedError(
                f"The saved model was trained with scikit-learn {trained_with} but this computer has "
                f"{sklearn.__version__}. Saved models are not portable across versions - "
                "retrain with:  python -m src.train")
        return {
            "model": joblib.load(models_dir / config.MODEL_FILENAME),
            "metadata": metadata,
            "schema": json.loads((models_dir / config.SCHEMA_FILENAME).read_text()),
        }
    except ModelNotTrainedError:
        raise
    except Exception as exc:
        raise ModelNotTrainedError(
            f"The saved model could not be loaded ({exc}). Retrain with: python -m src.train") from exc


def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip())


def validate_claim(claim: dict, schema: dict | None = None, strict: bool = True) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for one claim. Errors block prediction; warnings do not.

    strict=True  -> missing values are errors (used by the web form)
    strict=False -> missing values are allowed and imputed, with a warning
    """
    errors, warnings = [], []
    for col in config.RAW_NUMERIC:
        value = claim.get(col)
        if _is_missing(value):
            (errors if strict else warnings).append(
                f"'{col}' is missing" + ("." if strict else " and will be imputed."))
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            errors.append(f"'{col}' must be a number (got {value!r}).")
            continue
        if math.isnan(number) or math.isinf(number):
            errors.append(f"'{col}' must be a finite number.")
            continue
        lo, hi = config.VALIDATION_RULES[col]
        if not lo <= number <= hi:
            errors.append(f"'{col}' = {number:g} is outside the allowed range {lo:,} to {hi:,}.")

    for col in config.RAW_CATEGORICAL:
        value = claim.get(col)
        if _is_missing(value):
            (errors if strict else warnings).append(
                f"'{col}' is missing" + ("." if strict else " and will be treated as UNKNOWN."))
        elif schema and str(value).strip() not in schema["categorical"].get(col, []):
            warnings.append(f"'{col}' = '{value}' was not seen in training; it will be ignored by the encoder.")

    # consistency checks -> WARNINGS (the dataset itself contains a few such oddities)
    age, band = claim.get("age"), str(claim.get("age_of_policy_holder", "")).strip()
    try:
        age = float(age)
    except (TypeError, ValueError):
        age = None
    if age is not None and band in config.AGE_BANDS:
        lo, hi = config.AGE_BANDS[band]
        if not lo <= age <= hi:
            warnings.append(f"Age {age:g} does not fall in the age band '{band}'. Both values are used by the model.")
    om = config.ORDINAL_MAPS
    d_acc = om["days_policy_accident"].get(str(claim.get("days_policy_accident", "")).strip())
    d_clm = om["days_policy_claim"].get(str(claim.get("days_policy_claim", "")).strip())
    if d_acc is not None and d_clm is not None and d_clm < d_acc:
        warnings.append("Days between policy start and claim is shorter than days to the accident; "
                        "a claim normally follows the accident.")
    return errors, warnings


def predict_claim(claim: dict, artifacts: dict | None = None, strict: bool = True,
                  models_dir=config.MODELS_DIR) -> dict:
    """Score one claim with the saved hybrid model.

    Returns fraud probability, class, label and the four base-model scores.
    Raises ModelNotTrainedError / ClaimValidationError with readable messages.
    """
    artifacts = artifacts or load_artifacts(models_dir)
    model = artifacts["model"]
    errors, warnings = validate_claim(claim, artifacts.get("schema"), strict=strict)
    if errors:
        raise ClaimValidationError(errors)

    frame = to_model_frame(pd.DataFrame([claim]))      # same transformations as training
    comps = model.predict_components(frame)
    probability = float(model.meta_learner_.predict_proba(comps.values)[0, 1])
    probability = min(max(probability, 0.0), 1.0)
    predicted = int(probability >= model.threshold_)
    return {
        "fraud_probability": probability,
        "predicted_class": predicted,
        "label": config.LABEL_FRAUD if predicted else config.LABEL_GENUINE,
        "threshold": model.threshold_,
        "scores": {k: float(v) for k, v in comps.iloc[0].items()},
        "warnings": warnings,
    }
