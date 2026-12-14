
from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# Project paths
project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data" / "processed"
model_folder = project_folder / "models"

# Load untouched test dataset
X_test = pd.read_csv(data_folder / "X_test.csv")
y_test = pd.read_csv(data_folder / "y_test.csv").squeeze()

# Load trained model and preprocessor
preprocessor = joblib.load(model_folder / "preprocessor.pkl")
model = joblib.load(model_folder / "credit_risk_model.pkl")

# Transform test data
X_test_processed = preprocessor.transform(X_test)

# Get default probabilities
probabilities = model.predict_proba(X_test_processed)[:, 1]

# Final threshold selected using validation data
threshold = 0.45

predictions = (probabilities >= threshold).astype(int)

# Display results
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": predictions,
    "Default_Probability": probabilities
})

print("FINAL MODEL EVALUATION")
print("Classification Threshold:", threshold)

print("\nFIRST 15 PREDICTIONS:")
print(results.head(15))

print("\nACCURACY:")
print(accuracy_score(y_test, predictions))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, predictions))

print("\nROC-AUC SCORE:")
print(roc_auc_score(y_test, probabilities))

# Save final predictions
output_path = data_folder / "final_predictions.csv"
results.to_csv(output_path, index=False)

print("\nFINAL PREDICTIONS SAVED:", output_path)
