
from pathlib import Path
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Project paths
project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data" / "processed"
model_folder = project_folder / "models"

model_folder.mkdir(parents=True, exist_ok=True)

# Load training data
X_train = pd.read_csv(data_folder / "X_train.csv")
y_train = pd.read_csv(data_folder / "y_train.csv").squeeze()

# Load fitted preprocessor
preprocessor = joblib.load(model_folder / "preprocessor.pkl")

# Transform training data
X_train_processed = preprocessor.transform(X_train)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    random_state=42,
    class_weight="balanced"
)

# Train model
print("Training Random Forest model...")

model.fit(X_train_processed, y_train)

print("\nMODEL TRAINING COMPLETED!")

# Save trained model
model_path = model_folder / "credit_risk_model.pkl"

joblib.dump(model, model_path)

print("\nMODEL SAVED SUCCESSFULLY!")
print("MODEL LOCATION:", model_path)

print("\nTRAINING RECORDS:", len(X_train))
print("NUMBER OF FEATURES:", X_train_processed.shape[1])
print("NUMBER OF TREES:", model.n_estimators)
