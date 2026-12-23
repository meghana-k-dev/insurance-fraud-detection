# Insurance Fraud Detection - Evaluation Report
_Generated: 2026-12-21T22:15:59_

## Data
- Source: CSV file: fraud_oracle.csv
- Rows after cleaning: 15420 (duplicates dropped: 0)
- Train / test rows: 12336 / 3084 (stratified split)
- Fraud share (train / test): 6.0% / 6.0%

## Test-set results (untouched test data)
Hybrid threshold: 0.15 (fixed (user-configured))

| Model                   |   Threshold |   Accuracy |   Precision |   Recall |   F1-score |   ROC-AUC |   PR-AUC |   FPR |
|:------------------------|------------:|-----------:|------------:|---------:|-----------:|----------:|---------:|------:|
| Hybrid Ensemble         |        0.15 |      0.872 |       0.218 |    0.438 |      0.291 |     0.831 |    0.238 | 0.1   |
| Random Forest           |        0.56 |      0.801 |       0.174 |    0.622 |      0.272 |     0.817 |    0.205 | 0.188 |
| Decision Tree           |        0.77 |      0.876 |       0.206 |    0.373 |      0.265 |     0.814 |    0.187 | 0.092 |
| Isolation Forest        |        0.64 |      0.647 |       0.07  |    0.395 |      0.118 |     0.512 |    0.065 | 0.337 |
| K-Means (cluster risk)  |        0.07 |      0.439 |       0.083 |    0.827 |      0.15  |     0.658 |    0.087 | 0.585 |
| Majority-Class Baseline |        0.5  |      0.94  |       0     |    0     |      0     |     0.5   |    0.06  | 0     |

## Hybrid model confusion matrix
True negatives: 2609, false positives: 290, false negatives: 104, true positives: 81

## Hybrid model false-positive analysis
- False Positive Rate (FPR): 0.100 (10.0%)
- Genuine claims incorrectly flagged: 290
- Fraudulent claims missed: 104

## Hybrid model classification report
```
              precision    recall  f1-score   support

     Genuine       0.96      0.90      0.93      2899
       Fraud       0.22      0.44      0.29       185

    accuracy                           0.87      3084
   macro avg       0.59      0.67      0.61      3084
weighted avg       0.92      0.87      0.89      3084

```

## Reading these results
- Highest F1-score among the tested models: **Hybrid Ensemble** (0.291).
- Hybrid ROC-AUC: 0.831; PR-AUC: 0.238.
- Hybrid false positive rate: 10.0%.
- Cross-validated (training) hybrid ROC-AUC: 0.817.
- PR-AUC (Average Precision) evaluates precision and recall for the minority fraud class.
- FPR measures the proportion of genuine claims incorrectly flagged as potentially fraudulent.
- The majority-class baseline predicts every claim as genuine. It is included as a simple accuracy reference, not as a fraud detection model.
- Accuracy alone is misleading when fraud is rare; compare Recall, Precision, F1, ROC-AUC, PR-AUC and FPR.
- A single test split is a small sample; differences between models may be due to sampling variation.
- Isolation Forest and K-Means provide anomaly or cluster-risk signals; unusual or high-risk-cluster claims are not necessarily fraudulent.
- The output is a screening aid for investigators, not proof of fraud.