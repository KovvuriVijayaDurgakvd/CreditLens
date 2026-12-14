
from pathlib import Path
import pandas as pd

# Locate project folders
project_folder = Path(__file__).resolve().parent.parent

raw_path = project_folder / "data" / "raw" / "credit_risk_dataset.csv"
processed_folder = project_folder / "data" / "processed"

processed_folder.mkdir(parents=True, exist_ok=True)

# Load original dataset
df = pd.read_csv(raw_path)

print("ORIGINAL DATASET SHAPE:", df.shape)

# Step 1: Remove exact duplicates
df = df.drop_duplicates()

print("AFTER DUPLICATE REMOVAL:", df.shape)

# Step 2: Remove implausible applicant ages
invalid_age_count = (df["person_age"] > 100).sum()

df = df[df["person_age"] <= 100].copy()

print("INVALID AGE RECORDS REMOVED:", invalid_age_count)

# Step 3: Mark impossible employment lengths as missing
invalid_emp_count = (
    df["person_emp_length"] > df["person_age"]
).sum()

df.loc[
    df["person_emp_length"] > df["person_age"],
    "person_emp_length"
] = float("nan")

print("INVALID EMPLOYMENT VALUES MARKED MISSING:", invalid_emp_count)

# Step 4: Save cleaned dataset
output_path = processed_folder / "credit_risk_cleaned.csv"

df.to_csv(output_path, index=False)

print("\nFINAL DATASET SHAPE:", df.shape)
print("REMAINING MISSING VALUES:")
print(df.isnull().sum())

print("\nCLEANED DATASET SAVED:", output_path)

print("\nMEDIAN OF NUMERICAL COLUMNS:")

numerical_columns = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length"
]

print(df[numerical_columns].median())

print("\nMISSING VALUES IN NUMERICAL COLUMNS:")
print(df[numerical_columns].isnull().sum())
