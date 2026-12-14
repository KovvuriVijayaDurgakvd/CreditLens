
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Project paths
project_folder = Path(__file__).resolve().parent.parent

data_path = (
    project_folder / "data" / "processed" / "credit_risk_cleaned.csv"
)

output_folder = project_folder / "data" / "processed"
output_folder.mkdir(parents=True, exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(data_path)

# Separate input features and target
X = df.drop(
    columns=["loan_status", "loan_grade", "loan_int_rate"]
)
y = df["loan_status"]

print("TOTAL DATASET:", df.shape)
print("INPUT FEATURES:", X.shape)
print("TARGET:", y.shape)

# First split: 70% training and 30% temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Second split: divide temporary data equally
# 15% validation and 15% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Save all six datasets
X_train.to_csv(output_folder / "X_train.csv", index=False)
X_val.to_csv(output_folder / "X_val.csv", index=False)
X_test.to_csv(output_folder / "X_test.csv", index=False)

y_train.to_csv(output_folder / "y_train.csv", index=False)
y_val.to_csv(output_folder / "y_val.csv", index=False)
y_test.to_csv(output_folder / "y_test.csv", index=False)

# Display dataset shapes
print("\nTRAINING DATA SHAPE:", X_train.shape)
print("VALIDATION DATA SHAPE:", X_val.shape)
print("TESTING DATA SHAPE:", X_test.shape)

# Display target distributions
print("\nTRAINING TARGET DISTRIBUTION:")
print(y_train.value_counts(normalize=True) * 100)

print("\nVALIDATION TARGET DISTRIBUTION:")
print(y_val.value_counts(normalize=True) * 100)

print("\nTESTING TARGET DISTRIBUTION:")
print(y_test.value_counts(normalize=True) * 100)

print("\nTRAIN-VALIDATION-TEST SPLIT COMPLETED!")
