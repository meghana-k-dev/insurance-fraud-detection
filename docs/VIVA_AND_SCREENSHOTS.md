# Viva Questions and Answers

**1. What does your project do?**
It takes the details of an automobile insurance claim and estimates the probability that it is fraudulent, using four
models combined by a Logistic Regression. It helps investigators prioritise; it does not prove fraud.

**2. Why a hybrid / ensemble?** Different models notice different things: the forest and tree learn from labelled fraud,
Isolation Forest spots unusual claims, K-Means tells how risky similar claims were. A meta-learner learns how much to trust each.

**3. What is stacking?** Base models make predictions; a second model (meta-learner) uses those predictions as its inputs.

**4. Why Logistic Regression as the meta-learner?** It is simple, needs little data, gives calibrated probabilities and its weights are readable.

**5. What is data leakage? Where could it happen here?** Information from outside the training data influencing training - e.g.
fitting the scaler on all data, applying SMOTE before splitting, or training the meta-learner on in-sample predictions.
I avoid each of these (see report section 4).

**6. What are out-of-fold predictions?** In K-fold cross-validation each claim is predicted by models trained on the other folds, so the
prediction is "honest". These are used to train the meta-learner.

**7. What is SMOTE and why only on training data?** It synthesises new minority-class (fraud) samples by interpolating between
neighbouring frauds. If used before the split, near-copies of test claims would be in training and the score would be inflated.

**8. Why not apply SMOTE to Isolation Forest and K-Means?** Synthetic points would distort anomaly and density estimates, and
cluster fraud rates must come from real labels.

**9. Why is accuracy not enough?** Here only 6% of claims are fraud, so "always genuine" is about 94% accurate and catches no fraud - higher than my hybrid's 84.8% accuracy, which is why I report recall, precision, F1 and ROC-AUC.
Recall, precision, F1 and ROC-AUC show how fraud is actually handled.

**10. What is the trade-off between precision and recall?** A lower threshold catches more fraud (higher recall) but flags more honest
claims (lower precision). The threshold is chosen from training data (best F1) and is configurable.

**11. What does the Isolation Forest score mean?** How unusual the claim is compared with training claims. Unusual does not mean fraud.

**12. How is K-Means used with labels?** K-Means itself ignores labels. Afterwards each cluster's fraud rate is computed from training labels
and used as a feature.

**13. How do you handle a category never seen in training?** The one-hot encoder ignores it (all zeros) and the app shows a warning.

**14. How is a new claim processed?** Same feature engineering, same saved (already fitted) preprocessor, same base models, same meta-learner and threshold.

**15. Did the hybrid beat the single models?** Not clearly. On the test set the hybrid has ROC-AUC 0.828 and F1 0.288 versus 0.829 / 0.275 for the
Decision Tree and 0.816 / 0.262 for Random Forest. With only 185 frauds in the test set these differences are within noise, and the cross-validated
training AUCs tie (0.808 for hybrid and Decision Tree). The meta-learner gives Isolation Forest and K-Means almost no weight, so the hybrid is
effectively a blend of RF and DT here. (Re-check these numbers in your own `reports/evaluation_report.md`.)

**16. What are the limitations?** Small dataset, one test split, limited features, weak unsupervised signals, no explainability yet, possible bias, not a legal decision tool.

**17. Ethical concerns?** False accusations harm honest customers, and models can reflect bias in historical data. Hence human review and wording like "potentially fraudulent".

**17b. Why do you exclude `Year`, `PolicyNumber` and `RepNumber`?** IDs carry no real meaning, and `Year` only takes three past values, so the model would learn the calendar year instead of fraud patterns and could not handle a new claim.

**18. How would you improve it?** SHAP explanations, calibration, cost-sensitive thresholds, boosting models, more data, fairness audit, secure API and audit log.

**19. Why Streamlit?** It turns Python scripts into web apps quickly, ideal for demonstrations.

**20. How do you prove the code works?** 36 automated tests (`python -m pytest -q`) plus the evaluation on the untouched test set.

# Screenshots to capture
1. Terminal: `python -m src.train` finishing with the metrics table.
2. Terminal: `python -m pytest -q` showing all tests passing.
3. Dashboard with trained status, class distribution and key metrics.
4. Dataset Explorer: preview, missing-value summary, class distribution.
5. Train page: comparison table and bar chart.
6. Train page: confusion matrix and ROC curves (side by side).
7. Feature-importance chart.
8. Expander with the classification report and meta-learner weights.
9. Predict page: the three form sections.
10. Prediction result for a suspicious-looking claim (gauge, label, model scores, warning).
11. Prediction result for an ordinary claim.
12. Validation errors for an invalid claim (e.g. total not equal to sum of parts).
13. Prediction History page.
14. About page.
15. Files in `reports/figures/` (PNG versions for the written report).
