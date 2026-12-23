# Project Report Material
**An Enhanced Hybrid AI/ML Framework for Insurance Fraud Detection Using Ensemble Learning**

This text describes what the code actually does. It makes no claims of novelty or performance.
Stacking and the individual algorithms are well-known techniques; this project is an *implementation of a
hybrid approach*, and its usefulness must be demonstrated by the measured results in `reports/evaluation_report.md`.

## 1. Problem
Insurers receive many claims and can investigate only some. The system scores a claim so investigators can
prioritise. It is a binary classification problem with a strongly imbalanced target: 923 of 15,420 claims (5.99%) are fraud.

## 2. System architecture
```
                    TRAINING                                         INFERENCE (one claim)
   fraud_oracle.csv                                           Web form (Streamlit)
        |  data_loader.clean_dataset                                  |  predict.validate_claim
 clean rows + binary target                                           |  (ranges, warnings)
        |  preprocessing.to_model_frame (feature engineering)         |  preprocessing.to_model_frame
 stratified split --> TEST SET (kept aside)                           |  SAME saved preprocessor (transform only)
        |                                                             |  SAME base models
 TRAIN SET -> K-fold loop:                                            |  4 meta-features
     fit preprocessor | SMOTE | RF, DT, IF, K-Means on K-1 folds      |  Logistic Regression meta-learner
     score held-out fold  -> out-of-fold meta-features                |  probability >= threshold ?
        |                                                             v
 Logistic Regression meta-learner (on out-of-fold meta-features)   fraud probability + class + scores
 threshold from out-of-fold predictions (training only)
 final base models refit on the whole TRAIN set
        |
 evaluate on TEST SET -> metrics, plots, report, saved artifacts
```

## 3. Data preparation
- Dataset: `fraud_oracle.csv`, 15,420 claims, no duplicates. Headers are renamed to snake_case; target `FraudFound_P` -> `fraud_reported`.
- Unknown values are coded in the file: `Age = 0` (320 rows) and `'0'` in the claim month/weekday (1 row). They become missing and
  are imputed inside the pipeline. `'none'` is a genuine category and is kept.
- Not features: `PolicyNumber` and `RepNumber` (identifiers) and `Year` (1994-1996 only, so a new claim would be out of range).
- Model inputs = the 29 fields on the prediction form (5 numeric, 24 categorical).
- Derived features (13): numeric values for the price, vehicle-age and holder-age bands; ranks for days-since-policy-start,
  past claims, supplements, address change and number of cars; months between accident and claim; accident/claim-on-weekend flags;
  deductible-to-vehicle-price ratio. This dataset has no claim amounts, premium or incident hour, so the amount-based and
  hour-based features of the original brief are not possible.
- Derived features use one claim only and never the label, so they cannot leak. Division by zero gives a missing value.

## 4. Preprocessing and leakage prevention
| Rule | How it is done |
|---|---|
| Stratified split | `train_test_split(stratify=y)` before anything is fitted |
| Fit on training data only | imputers, scaler, encoder are fitted in `BaseModelBundle.fit` on training rows (per fold, and once on the full train set) |
| SMOTE only on training data | applied inside the bundle after preprocessing; validation folds and the test set never see it |
| Same transform at prediction | the fitted preprocessor is saved; single claims use `transform` only |
| Unknown categories | `OneHotEncoder(handle_unknown="ignore")` + warning in the UI |
| Missing numbers | median imputer fitted on training data |
| Fixed feature order/types | `to_model_frame` returns exactly `config.MODEL_FEATURES` as floats / objects |
| Meta-learner honesty | trained on out-of-fold predictions, never in-sample ones |
| Threshold | chosen from training out-of-fold predictions, never from test data |

**Design decision to explain in the viva:** the required diagram puts SMOTE before all four models. Here SMOTE feeds the
two supervised models only. Isolation Forest and K-Means are fitted on the **real** training rows, because synthetic SMOTE
points would distort anomaly/density estimates, and cluster fraud rates must be computed from real labels.

## 5. Algorithms
**SMOTE (Synthetic Minority Over-sampling Technique).** With few fraud cases, a classifier can score well by always
saying "genuine". SMOTE creates new fraud-like rows: pick a fraud claim, pick one of its k nearest fraud neighbours,
and create a point on the line between them. Training sees balanced classes. It must be applied after splitting and only
to training data; otherwise synthetic copies of test claims leak into training and scores look better than they are.

**Random Forest.** Many decision trees trained on random samples/feature subsets; averaging their votes gives a fraud
probability (`predict_proba`). Robust, handles mixed features, gives feature importance.

**Decision Tree.** One tree of if/then splits. Limited (`max_depth=5`, `min_samples_leaf=10`, pruning) to avoid
memorising the training set. Interpretable but less stable than a forest.

**Isolation Forest (unsupervised).** Builds random trees that isolate points; unusual claims are isolated with fewer splits
and get a higher anomaly score. The raw score is converted to a 0-1 value using the stored distribution of training
scores, so a claim's score does not depend on which other claims are scored with it. *Unusual is not the same as fraudulent*:
a rare but honest claim can score high.

**K-Means (unsupervised).** Groups similar claims into `N_CLUSTERS` clusters. Each cluster's risk is the fraud rate of its
**training** members, smoothed towards the overall rate so tiny clusters are not over-trusted:
`(frauds + prior*m) / (size + m)`. A new claim receives the risk of its nearest cluster.

**Logistic Regression meta-learner.** Takes the four scores (RF probability, DT probability, anomaly score, cluster risk)
and learns weights: `P(fraud) = sigmoid(b0 + w1*RF + w2*DT + w3*IF + w4*KM)`. It is simple (hard to overfit with 4 inputs),
its weights can be read (see the Train page), and it recalibrates probabilities that the SMOTE-trained forests make too high.

**Why out-of-fold predictions.** A forest scored on rows it was trained on is almost perfect, so a meta-learner trained on
those scores would over-trust it. In K-fold, each claim is scored by models that never saw it; the meta-learner learns from
those honest scores. Afterwards the base models are refit on all training data for deployment.

## 6. Evaluation
Computed on the untouched test set: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, classification report,
ROC curves, model comparison, feature importance, class distribution. Component models use thresholds tuned on
training out-of-fold scores. Because fraud is rare, accuracy alone misleads: **recall** is the share of frauds caught,
**precision** the share of alerts that are real fraud, **F1** their balance, **ROC-AUC** ranking quality independent of
threshold.

**Measured results (this dataset, seed 42, 3,084 test claims, 185 fraud):** hybrid ROC-AUC 0.828 / F1 0.288 / recall 0.514 /
precision 0.200; Random Forest 0.816 / 0.262; Decision Tree 0.829 / 0.275; Isolation Forest 0.538 / 0.112; K-Means 0.658 / 0.150.
Interpretation: the hybrid is on par with the best single models, not clearly better, and the differences are within sampling
noise for 185 frauds. The Isolation Forest is near chance and the meta-learner gives it and K-Means almost no weight
(0.05 and 0.1 vs 2.9 and 2.5 for RF and DT). Always answering "genuine" scores about 94% accuracy, so the hybrid's 84.8% accuracy
reflects its deliberate trade of accuracy for recall. Feature importance (Random Forest, impurity-based) ranks fault, base policy,
policy type and the claim weekday highest; impurity importance favours columns with many distinct values and does not imply causation.
For a stronger comparison, repeat the experiment with several random splits or nested cross-validation and report mean +- std.

## 7. Workflows
**Training:** load -> clean -> features -> split -> out-of-fold stacking -> meta-learner -> threshold -> final base models ->
test evaluation -> save model, metadata, schema, predictions, plots, report.
**Inference:** form -> validation -> `to_model_frame` -> saved preprocessor -> four base models -> meta-learner ->
probability -> compare with saved threshold -> label "Potentially Fraudulent" / "Likely Genuine" + warning that it is a
screening aid.

## 8. Limitations
Single insurer, 1994-1996, 6% fraud; noisy single split; no monetary amounts; weak unsupervised signals; the age-0 placeholder
is imputed; make names are misspelled in the source (kept so the form matches the data); no per-claim explanation, calibration study or fairness audit; local history file is not
an audit log; model files depend on the scikit-learn version.

## 9. Future enhancements
SHAP explanations, probability calibration, cost-sensitive thresholds, gradient-boosting base models, repeated/nested CV,
REST API (FastAPI), user authentication and secure audit logging, fairness/bias analysis, monitoring for data drift.
