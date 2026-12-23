# Data folder

`fraud_oracle.csv` - the dataset you supplied (15,420 automobile insurance claims, 1994-1996).
This is the file the project trains on by default (`config.DEFAULT_DATA_PATH`).

| Fact | Value |
|---|---|
| Rows / columns | 15,420 / 33 |
| Target | `FraudFound_P` (1 = fraud: 923 claims = 5.99%; 0 = genuine: 14,497) |
| Missing cells | none, but unknown values are coded: `Age = 0` (320 rows), `'0'` in `MonthClaimed` / `DayOfWeekClaimed` (1 row) |
| Not used as features | `PolicyNumber`, `RepNumber` (IDs), `Year` (only 1994-1996) |
| Note | `'none'` is a real category (e.g. no past claims), not a missing value |

There are **no claim amounts, premium or time-of-day columns** in this dataset, so features are built from
policy, driver, vehicle and timing fields (see `docs/PROJECT_REPORT.md`).

The loader renames the CamelCase headers to snake_case automatically (`FraudFound_P` -> `fraud_reported`,
`NumberOfSuppliments` -> `number_of_supplements`, ...). To use a newer copy, overwrite this file (or use the
Dataset Explorer page, which asks for confirmation and keeps a `.bak`) and retrain: `python -m src.train`.

Check the dataset's licence on its download page before publishing it. `.gitignore` keeps CSV files out of Git.

## No dataset?
`python -m src.train --synthetic` trains on **randomly generated** claims that copy this file's layout.
It only proves the software runs; its scores mean nothing about real fraud.
