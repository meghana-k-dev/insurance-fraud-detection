# Insurance Fraud Detection System
### An Enhanced Hybrid AI/ML Framework for Insurance Fraud Detection Using Ensemble Learning

A final-year B.Tech CSE (AI & ML) project. It estimates whether an automobile insurance claim is
**potentially fraudulent** or **likely genuine** using a hybrid stacking ensemble:

```
Claims CSV -> cleaning -> feature engineering -> stratified train/test split
  -> (inside each CV fold: fit preprocessing, SMOTE, base models)
  -> Random Forest + Decision Tree + Isolation Forest + K-Means
  -> 4 out-of-fold meta-features -> Logistic Regression meta-learner
  -> fraud probability -> threshold -> class
```

> The output is a **screening aid for investigators, not proof of fraud**. This project implements a
> hybrid approach; whether it beats single models must be shown by your own measured results.
> Nothing in this repository claims a specific accuracy.

## Dataset
Uses **`fraud_oracle.csv`** (15,420 claims, 5.99% fraud, target `FraudFound_P`), already placed in `data/`.
It has no claim amounts or premiums, so engineered features come from banded fields and timing
(details in `data/README.md` and `docs/PROJECT_REPORT.md`). Check its licence before publishing it.

## Results measured on this dataset
Single stratified split (80/20, seed 42), test set = 3,084 claims of which 185 are fraud. Thresholds were chosen
from training data only. Produced by `python -m src.train`; full output in `reports/evaluation_report.md`.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Hybrid Ensemble | 0.15 | 0.848 | 0.200 | 0.514 | 0.288 | 0.828 |
| Random Forest | 0.33 | 0.752 | 0.160 | 0.735 | 0.262 | 0.816 |
| Decision Tree | 0.65 | 0.820 | 0.181 | 0.568 | 0.275 | 0.829 |
| Isolation Forest | 0.05 | 0.106 | 0.059 | 0.935 | 0.112 | 0.538 |
| K-Means (cluster risk) | 0.07 | 0.439 | 0.083 | 0.827 | 0.150 | 0.658 |

How to read this honestly:
- **The hybrid is not clearly better.** Its ROC-AUC (0.828) is about the same as the Decision Tree (0.829) and
  slightly above Random Forest (0.816); with only 185 frauds in the test set these gaps are within noise.
  Its F1 is a little higher. In training cross-validation the hybrid (0.808) also matched the Decision Tree (0.808).
- **Isolation Forest is close to chance (ROC-AUC 0.54)** and K-Means is weak (0.66). The Logistic Regression
  meta-learner agrees: its weights are about 2.9 (RF) and 2.5 (DT) versus 0.05 (Isolation Forest) and 0.1 (K-Means).
  So here the unsupervised models add almost nothing - a finding you can discuss in your viva.
- **Accuracy is misleading:** always answering "genuine" would be about 94% accurate and catch no fraud.
  At the chosen threshold the hybrid catches 95 of 185 frauds (recall 51%) but raises 379 false alarms
  (precision 20%). Treat it as a modest screening signal, not a decision maker.
- Lower the threshold for more recall / less precision, raise it for the opposite (`--threshold`).

## Project structure
```
app.py                     Streamlit web app (6 pages)
config.py                  paths, seed, threshold, column lists, validation limits
requirements.txt
src/data_loader.py         load/validate/clean CSV, target encoding
src/feature_engineering.py ratios, vehicle age, night/rush-hour flags (safe division)
src/preprocessing.py       fixed feature frame, imputers, scaler, one-hot encoder, form schema
src/supervised_models.py   Random Forest, Decision Tree, SMOTE helper
src/unsupervised_models.py Isolation Forest scorer, K-Means cluster risk
src/hybrid_ensemble.py     out-of-fold stacking + Logistic Regression meta-learner
src/train.py               full training pipeline + saving artifacts
src/evaluate.py            metrics + Markdown report
src/predict.py             load model, validate and score ONE claim
src/visualizations.py      Plotly (app) + Matplotlib (PNG files)
src/history.py             local demo prediction history
src/synthetic_data.py      SYNTHETIC demo data (not real; used by the tests)
data/fraud_oracle.csv      your dataset
models/, reports/          trained model + evaluation outputs (trained on the real data)
tests/                     36 automated tests
docs/PROJECT_REPORT.md     methodology, architecture, algorithms, limitations
docs/VIVA_AND_SCREENSHOTS.md  viva Q&A + screenshots to capture
```

## Run it on Windows (VS Code)
Install Python 3.10-3.12 from python.org (tick **"Add python.exe to PATH"**) and VS Code. Then
**File -> Open Folder...** and choose `insurance-fraud-detection`, then **Terminal -> New Terminal** (PowerShell).

1. Create the virtual environment
   ```powershell
   python -m venv .venv
   ```
2. Activate it (the prompt should start with `(.venv)`)
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks scripts: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, retry.
3. Install dependencies
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. The dataset is already at `data\fraud_oracle.csv` (see `data/README.md`).
5. Train the models (about a minute)
   ```powershell
   python -m src.train
   ```
   (About one minute. A model trained on the real data is already included, so you can skip straight to step 6,
   but retrain if the app says the saved model was made with a different scikit-learn version.)
   Optional fixed threshold: `python -m src.train --threshold 0.2`.
6. Start the app
   ```powershell
   streamlit run app.py
   ```
7. Open **http://localhost:8501** if the browser does not open by itself. Stop with `Ctrl+C`.

You can also train from the app: **Train and Evaluate Models -> Train models**.

### Run the tests
```powershell
python -m pytest -q
```
They train a small model on synthetic data in a temporary folder (your real `models/` is untouched) and cover:
loading/cleaning, features, preprocessing, SMOTE, out-of-fold stacking, batch-independent anomaly scores,
cluster risk, probability range, label/threshold consistency, validation, missing & unknown values,
save/load consistency and app startup. The end-to-end "Predict" test is skipped until a model is trained.

### Retrain after changing the dataset
Replace `data\fraud_oracle.csv` (or use **Dataset Explorer -> Replace production dataset**, which asks for
confirmation and keeps a `.bak` copy) and run `python -m src.train` again. The app picks up the new model
automatically. Retrain too after upgrading scikit-learn - the app tells you when needed.

## App pages
Dashboard - Dataset Explorer - Train and Evaluate Models - Predict New Claim - Prediction History - About.
The prediction form (29 fields in 3 sections) asks only for fields the model was trained on, with dropdowns in logical
order. Out-of-range values are rejected with a message; odd combinations (age outside its age band, claim before
accident) give warnings. Derived features are created automatically.

## Troubleshooting
| Problem | Fix |
|---|---|
| `python` not recognised | Reinstall Python with "Add to PATH", or use `py -m venv .venv` |
| Activation blocked | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `ModuleNotFoundError: src` | Run commands from the project folder and use `python -m src.train` (not `python src\train.py`) |
| `ModuleNotFoundError: streamlit` (etc.) | Activate `.venv`, then `pip install -r requirements.txt` |
| "Target column 'fraud_reported' not found" | Wrong dataset: the CSV needs the `FraudFound_P` column (see `data/README.md`) |
| "Dataset not found" | Save the CSV as `data\fraud_oracle.csv` |
| "saved model was trained with scikit-learn X" | Run `python -m src.train` again |
| Port 8501 busy | `streamlit run app.py --server.port 8502` |
| Prediction form rejects my numbers | Read the message: it lists the allowed range of each field |
| Training slow | Lower `RF_TREES` / `N_FOLDS` in `config.py` |

## What was verified
Run on Linux with Python 3.12 against two library stacks (pandas 2.2 / scikit-learn 1.5 and pandas 3.0 /
scikit-learn 1.8): trained on the real `fraud_oracle.csv` with **identical metrics on both**, all 36 tests pass
(including loading the real file and an end-to-end form prediction), and the Streamlit server starts.
It has **not** been run on Windows. The included `.joblib` model was trained with scikit-learn 1.8.

## Limitations and future work
Only ~6% fraud and a 1994-1996 single-insurer dataset - results may not generalise; one test split is noisy (consider
repeated cross-validation for your report); no claim amounts in the data; Isolation Forest/K-Means add little here;
Random Forest importance favours many-valued columns (month, make) and is not proof of cause; no explainability per claim yet (SHAP is a natural next step);
no fairness audit; local history is not a secure audit log. Ideas: probability calibration, cost-sensitive
thresholds, SHAP explanations, XGBoost/LightGBM base learners, REST API, authentication, bias analysis.
