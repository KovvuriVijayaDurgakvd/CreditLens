
from pathlib import Path
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Project paths
project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data" / "processed"
model_folder = project_folder / "models"

model_folder.mkdir(parents=True, exist_ok=True)

# Load all three datasets
X_train = pd.read_csv(data_folder / "X_train.csv")
X_val = pd.read_csv(data_folder / "X_val.csv")
X_test = pd.read_csv(data_folder / "X_test.csv")

# Numerical features
numerical_columns = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_percent_income",
    "cb_person_cred_hist_length"
]

# Categorical features
categorical_columns = [
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file"
]

# Pipeline for numerical columns
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# Pipeline for categorical columns
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both pipelines
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# Fit ONLY on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform validation and testing data
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# Save fitted preprocessor
joblib.dump(preprocessor, model_folder / "preprocessor.pkl")

# Display results
print("ORIGINAL TRAINING SHAPE:", X_train.shape)
print("ORIGINAL VALIDATION SHAPE:", X_val.shape)
print("ORIGINAL TESTING SHAPE:", X_test.shape)

print("\nPROCESSED TRAINING SHAPE:", X_train_processed.shape)
print("PROCESSED VALIDATION SHAPE:", X_val_processed.shape)
print("PROCESSED TESTING SHAPE:", X_test_processed.shape)

print("\nCHECKING MISSING VALUES:")
print("Training contains NaN:", pd.isna(X_train_processed).any())
print("Validation contains NaN:", pd.isna(X_val_processed).any())
print("Testing contains NaN:", pd.isna(X_test_processed).any())

print("\nPREPROCESSOR SAVED SUCCESSFULLY!")
print("LOCATION:", model_folder / "preprocessor.pkl")
