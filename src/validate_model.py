
from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

# Project paths
project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data" / "processed"
model_folder = project_folder / "models"

# Load validation data
X_val = pd.read_csv(data_folder / "X_val.csv")
y_val = pd.read_csv(data_folder / "y_val.csv").squeeze()

# Load preprocessor and model
preprocessor = joblib.load(model_folder / "preprocessor.pkl")
model = joblib.load(model_folder / "credit_risk_model.pkl")

# Transform validation data
X_val_processed = preprocessor.transform(X_val)

# Get default probabilities
probabilities = model.predict_proba(X_val_processed)[:, 1]

print("VALIDATION THRESHOLD COMPARISON")
print("ROC-AUC:", round(roc_auc_score(y_val, probabilities), 4))

thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

results = []

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(y_val, predictions, zero_division=0)
    recall = recall_score(y_val, predictions, zero_division=0)
    f1 = f1_score(y_val, predictions, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1_Score": round(f1, 4),
        "False_Alarms": fp,
        "Missed_Defaults": fn,
        "Correct_Defaults": tp
    })

comparison = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON:")
print(comparison.to_string(index=False))

# Save comparison
output_path = data_folder / "threshold_comparison.csv"
comparison.to_csv(output_path, index=False)

print("\nCOMPARISON SAVED:", output_path)
