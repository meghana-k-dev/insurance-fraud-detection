
"""Repeat nested cross-validation using different random seeds.

Compares each sampling method and ensemble configuration separately.
The original 20% test set remains untouched.
"""

import importlib
import runpy
from pathlib import Path

import pandas as pd
import config
import src.hybrid_ensemble as hybrid_module


SEEDS = [42, 21, 7]

REPORTS_DIR = Path("reports")
INPUT_RESULTS = REPORTS_DIR / "nested_cv_results.csv"

DETAILED_OUTPUT = REPORTS_DIR / "repeated_validation_detailed.csv"
SUMMARY_OUTPUT = REPORTS_DIR / "repeated_validation_summary.csv"


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for seed in SEEDS:
        print("\n" + "=" * 65)
        print(f"REPEATED NESTED CROSS-VALIDATION - SEED {seed}")
        print("=" * 65)

        config.RANDOM_STATE = seed
        importlib.reload(hybrid_module)

        runpy.run_module(
            "src.nested_validation",
            run_name="__main__"
        )

        if not INPUT_RESULTS.exists():
            raise FileNotFoundError(
                f"Expected results file not found: {INPUT_RESULTS}"
            )

        results = pd.read_csv(INPUT_RESULTS)

        required_columns = [
            "Sampling method",
            "Experiment",
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "ROC-AUC",
            "PR-AUC",
        ]

        missing = [
            column for column in required_columns
            if column not in results.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns in nested validation results: {missing}"
            )

        results["Random Seed"] = seed
        all_results.append(results)

        print(f"\nSeed {seed} completed successfully.")

    detailed = pd.concat(all_results, ignore_index=True)
    detailed.to_csv(DETAILED_OUTPUT, index=False)

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "PR-AUC",
    ]

    summary = (
        detailed.groupby(
            ["Sampling method", "Experiment"]
        )[metric_columns]
        .agg(["mean", "std"])
        .round(4)
    )

    summary.to_csv(SUMMARY_OUTPUT)

    print("\n" + "=" * 65)
    print("REPEATED VALIDATION SUMMARY")
    print("=" * 65)

    print(summary.to_string())

    print("\nDetailed results saved to:")
    print(DETAILED_OUTPUT.resolve())

    print("\nSummary results saved to:")
    print(SUMMARY_OUTPUT.resolve())

    print("\nAll repeated validation experiments completed.")


if __name__ == "__main__":
    main()
