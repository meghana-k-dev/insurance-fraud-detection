# Models folder
Created by `python -m src.train` (or the Train page of the app):
- `hybrid_model.joblib` - ONE file holding the fitted preprocessing pipeline, Random Forest, Decision Tree,
  Isolation Forest (+ its score reference distribution), K-Means (+ cluster-risk mapping),
  Logistic Regression meta-learner and the decision threshold.
- `metadata.json` - training date, data source, metrics, threshold, library versions.
- `feature_schema.json` - feature list, numeric ranges and category lists used to build the prediction form.

Saved models only load with the same scikit-learn version that trained them; if you upgrade, retrain.
Do not commit large model files to GitHub unless your repository rules allow it.
