
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

data = pd.read_csv("reports/nested_cv_predictions.csv")

y = data["y_true"]
results = []

thresholds = [0.10, 0.15, 0.20, 0.25, 0.30]

for model in data.columns:
    if model == "y_true":
        continue

    for threshold in thresholds:
        predictions = (data[model] >= threshold).astype(int)

        precision = precision_score(y, predictions, zero_division=0)
        recall = recall_score(y, predictions, zero_division=0)
        f1 = f1_score(y, predictions, zero_division=0)

        results.append({
            "Model": model,
            "Threshold": threshold,
            "Precision": precision,
            "Recall": recall,
            "F1": f1
        })

results_df = pd.DataFrame(results)

best = results_df.loc[
    results_df.groupby("Model")["F1"].idxmax()
]

print(best.sort_values("F1", ascending=False).to_string(index=False))
