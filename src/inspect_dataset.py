
from pathlib import Path
import pandas as pd

# Find the project folder
project_folder = Path(__file__).resolve().parent.parent

# Locate the dataset
dataset_path = project_folder / "data" / "raw" / "credit_risk_dataset.csv"

# Load the CSV file
df = pd.read_csv(dataset_path)

# Display dataset information
print("DATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nTOTAL MISSING VALUES:")
print(df.isnull().sum().sum())

print("\nMISSING VALUE PERCENTAGES:")
print((df.isnull().mean() * 100).round(2))

print("\nSTATISTICAL SUMMARY:")
print(df.describe())

print("\nCATEGORICAL COLUMN VALUES:")

categorical_columns = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file"
]

for column in categorical_columns:
    print(f"\n{column}:")
    print(df[column].value_counts())

print("\nNUMERICAL COLUMN SUMMARY:")
print(df.describe().T)

print("\nAPPLICANTS ABOVE AGE 100:")
print(df[df["person_age"] > 100])

print("\nEMPLOYMENT LENGTH ABOVE 60 YEARS:")
print(df[df["person_emp_length"] > 60])

print("\nCREDIT HISTORY LONGER THAN APPLICANT AGE:")
print(
    df[
        df["cb_person_cred_hist_length"] >
        df["person_age"]
    ]
)

print("\nLOAN STATUS DISTRIBUTION:")
print(df["loan_status"].value_counts())

print("\nLOAN STATUS PERCENTAGES:")
print(df["loan_status"].value_counts(normalize=True) * 100)

print("\nDUPLICATE ROW ANALYSIS:")

duplicate_count = df.duplicated().sum()

print("Total duplicate rows:", duplicate_count)

print("\nSAMPLE DUPLICATE RECORDS:")
print(df[df.duplicated(keep=False)].head(10))

print("\nDUPLICATE TARGET ANALYSIS:")

duplicate_rows = df[df.duplicated(keep=False)]

print(
    duplicate_rows.groupby("loan_status").size()
)

print("\nDUPLICATE RECORDS WITH BOTH TARGET VALUES:")

target_counts = (
    duplicate_rows.groupby(
        list(df.columns.drop("loan_status"))
    )["loan_status"]
    .nunique()
)

print("Identical input records with conflicting targets:")
print((target_counts > 1).sum())
