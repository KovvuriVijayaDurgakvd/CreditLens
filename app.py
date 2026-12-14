import logging
import math
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# --------------------------------------------------
# Paths and saved ML artifacts
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "credit_risk_model.pkl"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

if not PREPROCESSOR_PATH.is_file():
    raise FileNotFoundError(f"Preprocessor not found: {PREPROCESSOR_PATH}")

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

# Keep the threshold selected during validation.
THRESHOLD = 0.45

# The cleaned training data had a maximum loan_percent_income of 0.83.
# This is a limitation of this prototype's training data, not a universal
# lending rule. Inputs above this range are rejected rather than extrapolated.
MAX_TRAINING_LOAN_PERCENT_INCOME = 0.83

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)


def read_number(field_name, display_name):
    """Read and validate one finite numeric form value."""
    raw_value = request.form.get(field_name, "").strip()

    if not raw_value:
        raise ValueError(f"{display_name} is required.")

    try:
        value = float(raw_value)
    except ValueError:
        raise ValueError(f"{display_name} must be a valid number.")

    if not math.isfinite(value):
        raise ValueError(f"{display_name} must be a finite number.")

    return value


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Read numeric inputs.
        person_age = read_number("person_age", "Age")
        person_income = read_number("person_income", "Annual income")
        person_emp_length = read_number(
            "person_emp_length", "Employment length"
        )
        loan_amnt = read_number("loan_amnt", "Loan amount")
        cb_person_cred_hist_length = read_number(
            "cb_person_cred_hist_length", "Credit history length"
        )

        # Read categorical inputs.
        person_home_ownership = request.form.get(
            "person_home_ownership", ""
        ).strip()

        loan_intent = request.form.get("loan_intent", "").strip()

        cb_person_default_on_file = request.form.get(
            "cb_person_default_on_file", ""
        ).strip()

        # Validate numeric inputs.
        if not 18 <= person_age <= 100:
            raise ValueError("Age must be between 18 and 100.")

        if person_income <= 0:
                        raise ValueError("Annual income must be greater than zero.")

        if person_emp_length < 0 or person_emp_length > person_age:
            raise ValueError("Please enter a valid employment length.")

        if loan_amnt <= 0:
            raise ValueError("Loan amount must be greater than zero.")

        if not 0 <= cb_person_cred_hist_length <= person_age:
            raise ValueError("Please enter a valid credit history length.")

        # Validate categorical inputs against the categories used by the app.
        valid_home = {"RENT", "OWN", "MORTGAGE", "OTHER"}
        valid_intents = {
            "PERSONAL",
            "EDUCATION",
            "MEDICAL",
            "VENTURE",
            "HOMEIMPROVEMENT",
            "DEBTCONSOLIDATION",
        }
        valid_default = {"N", "Y"}

        if person_home_ownership not in valid_home:
            raise ValueError("Invalid home ownership selection.")

        if loan_intent not in valid_intents:
            raise ValueError("Invalid loan purpose.")

        if cb_person_default_on_file not in valid_default:
            raise ValueError("Invalid default history selection.")

        # Calculate this feature on the server; do not trust a browser value.
        loan_percent_income = loan_amnt / person_income

        if loan_percent_income > MAX_TRAINING_LOAN_PERCENT_INCOME:
            raise ValueError(
                "This input is outside the loan-to-income range represented "
                "in this model's training data (maximum 83%). This is a "
                "prototype data limitation, not a general lending rule."
            )

        # Keep the nine features in the exact order expected by the preprocessor.
        input_data = pd.DataFrame([{
            "person_age": person_age,
            "person_income": person_income,
            "person_home_ownership": person_home_ownership,
            "person_emp_length": person_emp_length,
            "loan_intent": loan_intent,
            "loan_amnt": loan_amnt,
            "loan_percent_income": loan_percent_income,
            "cb_person_default_on_file": cb_person_default_on_file,
            "cb_person_cred_hist_length": cb_person_cred_hist_length,
        }])

        processed_data = preprocessor.transform(input_data)
        score = float(model.predict_proba(processed_data)[0][1])

        if not math.isfinite(score) or not 0 <= score <= 1:
            raise RuntimeError("The model returned an invalid score.")

        if score >= THRESHOLD:
            prediction = "HIGH CREDIT RISK"
            color = "#ef4444"
            description = (
                "The model identifies this application as belonging "
                "to the higher-risk category."
            )
        else:
            prediction = "LOW CREDIT RISK"
            color = "#22c55e"
            description = (
                "The model identifies this application as belonging "
                "to the lower-risk category."
            )

        return render_template(
            "result.html",
            prediction=prediction,
            color=color,
            score=round(score * 100, 2),
            description=description,
        )

    except (ValueError, TypeError, KeyError) as error:
        # These are expected input errors; show a helpful message to the user.
        return render_template("index.html", error=str(error)), 400

    except Exception:
        # Keep technical details in the server log, not in the browser.
        app.logger.exception("Unexpected error while processing a prediction.")
        return render_template(
            "index.html",
            error=(
                "Something went wrong while analyzing the application. "
                "Please check your inputs and try again."
            ),
        ), 500


if __name__ == "__main__":
    # Debug is off by default. Set CREDITLENS_DEBUG=1 only for local debugging.
    debug_enabled = os.getenv("CREDITLENS_DEBUG", "0") == "1"
    app.run(host="127.0.0.1", port=5000, debug=debug_enabled)
