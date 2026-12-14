CreditLens
CreditLens is a machine-learning prototype that analyzes a loan applicant's input details and classifies the application into a lower-risk or higher-risk category.

It uses a trained Random Forest classifier and a Flask web interface. The project is intended for learning and demonstration; it is not a real lending or credit-approval system.
What the application does
1. Collects applicant and loan information through a web form.
2. Calculates the loan amount as a percentage of annual income on the server.
3. Applies the saved preprocessing pipeline.
4. Uses the saved Random Forest model to estimate a default score.
5. Applies a classification threshold of 0.45 to display a risk category.
The displayed score is an uncalibrated model score. It must not be interpreted as a calibrated real-world probability, a credit score, or a loan approval/rejection decision.
Technologies
- Python 3.11
- Flask
- Pandas and NumPy
- Scikit-learn
- Joblib
- HTML, CSS and JavaScript
Project structure
credit_risk_ml_project/
├── app.py
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── credit_risk_dataset.csv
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
├── models/
│   ├── credit_risk_model.pkl
│   └── preprocessor.pkl
├── src/
│   ├── inspect_dataset.py
│   ├── preprocess_data.py
│   ├── split_data.py
│   ├── preprocess_features.py
│   ├── train_model.py
│   ├── validate_model.py
│   ├── evaluate_model.py
│   └── final_evaluation.py
├── static/
│   ├── animations.css
│   └── style.css
└── templates/
    ├── index.html
    └── result.html
Model information
- Algorithm: Random Forest Classifier
- Number of trees: 300
- Maximum tree depth: 12
- Random state: 42
- Class weighting: balanced
- Classification threshold: 0.45
The model was trained using nine input features:
1. person_age
2. person_income
3. person_home_ownership
4. person_emp_length
5. loan_intent
6. loan_amnt
7. loan_percent_income
8. cb_person_default_on_file
9. cb_person_cred_hist_length
loan_grade and loan_int_rate were excluded from the model inputs because they may represent information determined during or after a lending decision. The intention was to use applicant and loan-request information for a before-decision prototype.
Recorded evaluation results
The recorded final test evaluation at threshold 0.45 was:
Metric	Result
Accuracy	83.50%
ROC-AUC	0.8811
High-risk class precision	0.60
High-risk class recall	0.72
High-risk class F1-score	0.66


These are results from the project's recorded test evaluation, not a guarantee of performance on new applicants or other datasets.
Run locally on Windows
1. Open the project folder
cd D:\credit_risk_ml_project
2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate
3. Install the pinned dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
4. Confirm the required model files exist
Check that these files are present:
models\credit_risk_model.pkl
models\preprocessor.pkl
The application loads these existing files. Running app.py does not retrain the model.
5. Start the Flask application
python app.py
Open this address in your browser:
http://127.0.0.1:5000
Debug mode is off by default. For local debugging only, you can enable it in Command Prompt with:
set CREDITLENS_DEBUG=1
python app.py
To return to the default setting, close that Command Prompt window or run:
set CREDITLENS_DEBUG=0
Input validation and known limitations
- The server validates numeric and categorical form inputs.
- The loan-to-income ratio is calculated by the server rather than trusted from the browser.
- The cleaned training data contained loan-to-income ratios up to 0.83 (83%). This prototype rejects higher ratios because they are outside the range represented in its training data. This is a model-scope restriction, not a universal lending rule.
- The model's training data has limited coverage of some applicant profiles. Predictions outside the training distribution may be unreliable.
- The score is not calibrated.
- The project has not been established as fair, unbiased, secure for production lending, or compliant with lending regulations.
- Do not use this prototype to make real credit decisions.
Repository notes
The .pkl files are required for running the web application. Keep the model and preprocessor together because the preprocessor transforms form inputs into the feature representation expected by the trained model.

For reproducibility, use the package versions listed in requirements.txt and the Python version noted above.