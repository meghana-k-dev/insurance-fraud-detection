"""SYNTHETIC DEMONSTRATION DATA - NOT REAL INSURANCE CLAIMS.

Used ONLY by the automated tests and as a fallback when the real CSV is missing.
It copies the column layout and category names of 'fraud_oracle.csv' (original CamelCase
headers), but every value is random and the fraud label follows a simple invented rule
(about 6% fraud). Scores obtained on it say NOTHING about real fraud detection.

Run:  python -m src.synthetic_data
"""
import argparse

import numpy as np
import pandas as pd

import config

CATS = {
    "Month": config.MONTHS, "DayOfWeek": config.WEEKDAYS,
    "Make": ["Honda", "Toyota", "Ford", "Mazda", "Chevrolet", "Pontiac", "Accura", "Dodge",
             "Mercury", "Jaguar", "Nisson", "VW", "Saab", "Saturn", "Porche", "BMW", "Mecedes", "Ferrari", "Lexus"],
    "AccidentArea": ["Urban", "Rural"], "DayOfWeekClaimed": config.WEEKDAYS, "MonthClaimed": config.MONTHS,
    "Sex": ["Female", "Male"], "MaritalStatus": ["Single", "Married", "Widow", "Divorced"],
    "Fault": ["Policy Holder", "Third Party"],
    "PolicyType": ["Sport - Liability", "Sport - Collision", "Sedan - Liability", "Utility - All Perils",
                   "Sedan - All Perils", "Sedan - Collision", "Utility - Collision", "Utility - Liability",
                   "Sport - All Perils"],
    "VehicleCategory": ["Sport", "Utility", "Sedan"],
    "VehiclePrice": list(config.MIDPOINT_MAPS["vehicle_price"]),
    "Days_Policy_Accident": list(config.ORDINAL_MAPS["days_policy_accident"]),
    "Days_Policy_Claim": list(config.ORDINAL_MAPS["days_policy_claim"]),
    "PastNumberOfClaims": ["none", "1", "2 to 4", "more than 4"],
    "AgeOfVehicle": list(config.MIDPOINT_MAPS["age_of_vehicle"]),
    "AgeOfPolicyHolder": list(config.MIDPOINT_MAPS["age_of_policy_holder"]),
    "PoliceReportFiled": ["No", "Yes"], "WitnessPresent": ["No", "Yes"],
    "AgentType": ["External", "Internal"],
    "NumberOfSuppliments": ["none", "1 to 2", "3 to 5", "more than 5"],
    "AddressChange_Claim": list(config.ORDINAL_MAPS["address_change_claim"]),
    "NumberOfCars": list(config.ORDINAL_MAPS["number_of_cars"]),
    "BasePolicy": ["Liability", "Collision", "All Perils"],
}
# Weighted so the banded fields look roughly like the real data (mostly "more than 30" days, etc.)
WEIGHTS = {"Days_Policy_Accident": [.005, .005, .005, .005, .98], "Days_Policy_Claim": [.001, .005, .005, .989],
           "PastNumberOfClaims": [.45, .30, .20, .05], "NumberOfSuppliments": [.45, .25, .2, .1],
           "AddressChange_Claim": [.95, .01, .01, .02, .01], "NumberOfCars": [.95, .03, .01, .005, .005]}


def generate_synthetic_claims(n_rows: int = 2000, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Random claims table with the real dataset's columns (original headers)."""
    rng = np.random.default_rng(seed)
    data = {k: rng.choice(v, n_rows, p=WEIGHTS.get(k)) for k, v in CATS.items()}
    age = rng.integers(18, 75, n_rows)
    age[rng.random(n_rows) < 0.02] = 0      # mimic the real file's "age 0 = unknown" quirk
    ded = rng.choice([300, 400, 500, 700], n_rows, p=[.01, .95, .02, .02])

    logit = (-4.7 + 1.2 * (data["Fault"] == "Policy Holder") + 0.8 * (data["BasePolicy"] == "All Perils")
             + 0.7 * (data["AgentType"] == "External") + 0.6 * (data["PastNumberOfClaims"] == "more than 4")
             + 0.5 * (data["PoliceReportFiled"] == "No") + rng.normal(0, 0.8, n_rows))
    fraud = rng.random(n_rows) < 1 / (1 + np.exp(-logit))

    df = pd.DataFrame({
        "Month": data["Month"], "WeekOfMonth": rng.integers(1, 6, n_rows), "DayOfWeek": data["DayOfWeek"],
        "Make": data["Make"], "AccidentArea": data["AccidentArea"], "DayOfWeekClaimed": data["DayOfWeekClaimed"],
        "MonthClaimed": data["MonthClaimed"], "WeekOfMonthClaimed": rng.integers(1, 6, n_rows),
        "Sex": data["Sex"], "MaritalStatus": data["MaritalStatus"], "Age": age, "Fault": data["Fault"],
        "PolicyType": data["PolicyType"], "VehicleCategory": data["VehicleCategory"],
        "VehiclePrice": data["VehiclePrice"], "FraudFound_P": fraud.astype(int),
        "PolicyNumber": np.arange(1, n_rows + 1), "RepNumber": rng.integers(1, 17, n_rows),
        "Deductible": ded, "DriverRating": rng.integers(1, 5, n_rows),
        "Days_Policy_Accident": data["Days_Policy_Accident"], "Days_Policy_Claim": data["Days_Policy_Claim"],
        "PastNumberOfClaims": data["PastNumberOfClaims"], "AgeOfVehicle": data["AgeOfVehicle"],
        "AgeOfPolicyHolder": data["AgeOfPolicyHolder"], "PoliceReportFiled": data["PoliceReportFiled"],
        "WitnessPresent": data["WitnessPresent"], "AgentType": data["AgentType"],
        "NumberOfSuppliments": data["NumberOfSuppliments"], "AddressChange_Claim": data["AddressChange_Claim"],
        "NumberOfCars": data["NumberOfCars"], "Year": rng.choice([1994, 1995, 1996], n_rows),
        "BasePolicy": data["BasePolicy"],
    })
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create SYNTHETIC demo claims (not real data).")
    parser.add_argument("--rows", type=int, default=2000)
    args = parser.parse_args()
    config.DATA_DIR.mkdir(exist_ok=True)
    generate_synthetic_claims(args.rows).to_csv(config.SYNTHETIC_DATA_PATH, index=False)
    print(f"Wrote SYNTHETIC demo data to {config.SYNTHETIC_DATA_PATH}\n"
          "This is NOT real insurance data; results on it are meaningless for real fraud detection.")
