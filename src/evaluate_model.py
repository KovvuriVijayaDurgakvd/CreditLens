
from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

# Project paths
project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data" / "processed"
model_folder = project_folder / "models"

# Load test data
X_test = pd.read_csv(data_folder / "X_test.csv")
y_test = pd.read_csv(data_folder / "y_test.csv").squeeze()

# Load saved preprocessing pipeline and model
preprocessor = joblib.load(model_folder / "preprocessor.pkl")
model = joblib.load(model_folder / "credit_risk_model.pkl")

# Transform test data
X_test_processed = preprocessor.transform(X_test)

# Calculate default probabilities
probabilities = model.predict_proba(X_test_processed)[:, 1]

# Set classification threshold
threshold = 0.40

# Generate predictions using the new threshold
predictions = (probabilities >= threshold).astype(int)

# Create results table
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": predictions,
    "Default_Probability": probabilities
})

# Display predictions
print("CLASSIFICATION THRESHOLD:", threshold)

print("\nFIRST 15 PREDICTIONS WITH PROBABILITY:")
print(results.head(15))

# Prediction counts
print("\nPREDICTION COUNTS:")
print(results["Predicted"].value_counts())

# Accuracy
print("\nACCURACY:")
print(accuracy_score(y_test, predictions))

# Confusion matrix
print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

# Classification report
print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, predictions))
