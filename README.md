# CreditLens

**CreditLens** is a machine-learning prototype that analyzes loan applicant information and classifies applications into lower-risk or higher-risk categories.

It uses a trained Random Forest classifier and a Flask web interface. This project is intended for educational and demonstration purposes. It is **not a real lending or credit-approval system**.

## What the Application Does

1. Collects applicant and loan information through a web form.
2. Calculates the loan amount as a percentage of annual income on the server.
3. Applies the saved preprocessing pipeline.
4. Uses the saved Random Forest model to estimate a default score.
5. Applies a classification threshold of `0.45` to display a risk category.

**Important:** The displayed score is an uncalibrated model score. It must not be interpreted as a calibrated real-world probability, a credit score, or a loan approval/rejection decision.

## Technologies Used

- Python 3.11
- Flask
- Pandas
- NumPy
- Scikit-learn
- Joblib
- HTML
- CSS
- JavaScript

## Project Structure

```text
credit_risk_ml_project/
│
├── app.py
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   └── credit_risk_dataset.csv
│   │
│   └── processed/
│       ├── credit_risk_cleaned.csv
│       ├── final_predictions.csv
│       ├── threshold_comparison.csv
│       ├── X_train.csv
│       ├── X_val.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       ├── y_val.csv
│       └── y_test.csv
│
├── models/
│   ├── credit_risk_model.pkl
│   └── preprocessor.pkl
│
├── src/
│   ├── inspect_dataset.py
│   ├── preprocess_data.py
│   ├── split_data.py
│   ├── preprocess_features.py
│   ├── train_model.py
│   ├── validate_model.py
│   ├── evaluate_model.py
│   └── final_evaluation.py
│
├── static/
│   ├── animations.css
│   └── style.css
│
└── templates/
    ├── index.html
    └── result.html
```

## Model Information

The project uses a **Random Forest Classifier** with the following configuration:

| Parameter | Value |
|---|---|
| Algorithm | Random Forest Classifier |
| Number of trees | 300 |
| Maximum tree depth | 12 |
| Random state | 42 |
| Class weighting | Balanced |
| Classification threshold | 0.45 |

### Model Input Features

The model was trained using nine input features:

1. `person_age`
2. `person_income`
3. `person_home_ownership`
4. `person_emp_length`
5. `loan_intent`
6. `loan_amnt`
7. `loan_percent_income`
8. `cb_person_default_on_file`
9. `cb_person_cred_hist_length`

The features `loan_grade` and `loan_int_rate` were excluded because they may represent information determined during or after a lending decision. The intention was to build a before-decision prototype using applicant and loan-request information.

## Recorded Model Evaluation Results

The recorded final test evaluation at a classification threshold of `0.45` produced the following results:

| Metric | Result |
|---|---:|
| Accuracy | 83.50% |
| ROC-AUC | 0.8811 |
| High-risk class precision | 0.60 |
| High-risk class recall | 0.72 |
| High-risk class F1-score | 0.66 |

These results represent the project's recorded test evaluation. They do not guarantee performance on new applicants or other datasets.

## Run CreditLens Locally on Windows

### 1. Open the project folder

```cmd
cd D:\credit_risk_ml_project
```

### 2. Create a virtual environment

```cmd
python -m venv .venv
```

### 3. Activate the virtual environment

```cmd
.venv\Scripts\activate
```

### 4. Install dependencies

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Check the model files

Make sure these files are present:

```text
models\credit_risk_model.pkl
models\preprocessor.pkl
```

The application loads these existing files. Running `app.py` does not retrain the model.

### 6. Start the Flask application

```cmd
python app.py
```

Open the following address in your browser:

http://127.0.0.1:5000

Debug mode is disabled by default.

For local debugging only, you can enable it in Command Prompt:

```cmd
set CREDITLENS_DEBUG=1
python app.py
```

To return to the default setting, close that Command Prompt window or run:

```cmd
set CREDITLENS_DEBUG=0
```

## Input Validation and Known Limitations

- The server validates numeric and categorical form inputs.
- The loan-to-income ratio is calculated on the server rather than trusted from the browser.
- The cleaned training data contained loan-to-income ratios up to `0.83` (83%). This prototype rejects higher ratios because they are outside the range represented in its training data. This is a model-scope restriction, not a universal lending rule.
- The training data has limited coverage of some applicant profiles. Predictions outside the training distribution may be unreliable.
- The model score is not calibrated.
- The project has not been established as fair, unbiased, secure for production lending, or compliant with lending regulations.
- Do not use this prototype to make real credit decisions.

## Automated Testing

CreditLens includes an automated test suite built using Python's `unittest` framework and Flask's test client.

### Run the tests

```cmd
python -m unittest test_app -v
```

### Test coverage

The test suite verifies:

1. Homepage availability.
2. Successful prediction for valid applicant details.
3. Rejection of missing inputs.
4. Rejection of invalid numeric inputs.
5. Rejection of invalid categorical inputs.
6. Enforcement of the loan-to-income ratio limit.

**Latest test result:** 6 tests passed successfully.
## Repository Notes

The `.pkl` files are required to run the web application. Keep the trained model and preprocessor together because the preprocessor transforms form inputs into the feature representation expected by the trained model.

For reproducibility, use the package versions listed in `requirements.txt` and the Python version specified above.

---

**Project:** CreditLens  
**Purpose:** Educational machine-learning and web application demonstration.
