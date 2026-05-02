# Explainable AI-Based Credit Risk Prediction System using SHAP and LIME

This project predicts whether a credit card customer is likely to default and converts the calibrated probability into three risk bands.

By default the bands start as:

- Low Risk: 0% to 30%
- Medium Risk: 31% to 70%
- High Risk: 71% to 100%

After training, the system tunes these thresholds using validation data and saves the selected values in models/risk_thresholds.json.

It uses the UCI Default of Credit Card Clients dataset, compares Logistic Regression, Random Forest, and XGBoost, saves the best model with joblib, and explains each prediction using SHAP and LIME.

It also adds probability calibration so the default score is more reliable for credit risk decisions, not just the predicted class.

## Problem Statement

Financial institutions need a system that can predict credit default risk early and explain why a customer is classified as risky or safe. A plain black-box model is not enough for banking decisions because analysts, managers, and reviewers need interpretable reasons.

In addition, the predicted probability itself must be trustworthy. A model can be good at classification but still produce overconfident or underconfident risk scores, which is why probability calibration is important.

## Probability Calibration for Reliable Credit Risk Scoring

Probability calibration means adjusting a model’s raw probability output so that a score like 0.80 really behaves like an 80% risk estimate in practice. In simple words, it makes the model’s confidence more realistic.

This is important in credit risk prediction because banks often use probability, not just class labels, to set review thresholds, approve loans, or trigger manual checks. A calibrated model gives more dependable risk scoring.

The project applies calibration after training the best base model using `CalibratedClassifierCV` and compares:

- Sigmoid calibration / Platt scaling
- Isotonic calibration

The best calibrated model is selected using lower Brier Score and Log Loss.

## Threshold Tuning for Dynamic Risk Bands

Threshold tuning means the system searches for the best cutoffs that split customers into Low, Medium, and High risk groups. Instead of using fixed rules for every dataset, the model tests many threshold pairs on validation data and chooses the ones that minimize business cost while keeping high-risk recall strong.

Fixed thresholds may not be reliable because the probability distribution changes across time, portfolios, and economic conditions. A cutoff that worked last year can under-detect high-risk customers this year. Tuning thresholds makes the decision bands more adaptive and business-aware.

## Model Explainability Export as PDF

Explainability export allows analysts and reviewers to download SHAP and LIME evidence for each customer prediction. This is useful in credit risk systems because decisions often require auditable justification, and a PDF report creates a consistent, shareable record for compliance and review.

## Objectives

1. Load and clean the UCI credit card default dataset.
2. Preprocess the data and scale numeric features.
3. Train and compare Logistic Regression, Random Forest, and XGBoost.
4. Evaluate models using Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix.
5. Save the best model and preprocessing objects using joblib.
6. Add probability calibration for more reliable default scores.
7. Compare sigmoid and isotonic calibration methods.
8. Tune risk thresholds using validation data and business cost rules.
9. Convert calibrated default probability into Low, Medium, or High risk using tuned thresholds.
10. Explain predictions using SHAP for global and local interpretation.
11. Explain individual customer predictions using LIME.
12. Build a professional Streamlit web application.

## System Architecture

1. Data layer: Download the UCI dataset and store it in data/raw.
2. Preprocessing layer: Clean invalid categories, handle missing values, split data, and scale features.
3. Model layer: Train Logistic Regression, Random Forest, and XGBoost.
4. Evaluation layer: Compare performance metrics and select the best model.
5. Calibration layer: Calibrate the best model and compare sigmoid vs isotonic calibration.
6. Threshold tuning layer: Tune Low/Medium/High cutoffs using validation data and business cost.
7. Explainability layer: Generate SHAP and LIME explanations.
8. Presentation layer: Display predictions and analytics in Streamlit.

## Module Description

- src/data_preprocessing.py: Download, clean, preprocess, split, and scale the dataset.
- src/model_training.py: Train models, evaluate them, select the best one, and save artifacts.
- src/prediction.py: Load the trained artifact and make a probability-based prediction.
- src/threshold_tuning.py: Tune Low/Medium/High thresholds using validation data and business cost.
- src/explainability.py: Generate SHAP and LIME explanations and convert them into human-readable reasons.
- src/report_generator.py: Build PDF reports with SHAP and LIME visuals for each prediction.
- app.py: Streamlit application with Home, Predict Customer, and Model Dashboard pages.

## Algorithm Explanation

### 1. Logistic Regression
Used as a strong baseline model for binary classification. It is fast, interpretable, and useful for comparison.

### 2. Random Forest
A tree ensemble model that captures nonlinear relationships and feature interactions.

### 3. XGBoost
A gradient boosting model that often performs strongly on structured tabular datasets.

### 4. Probability Calibration
CalibratedClassifierCV wraps the best model and improves probability reliability using sigmoid or isotonic calibration.

### 5. Threshold Tuning
Threshold tuning searches for two cutoffs: low-to-medium and medium-to-high. It evaluates many combinations on validation data and chooses the pair that minimizes business cost while maintaining strong recall and F1-score for high-risk customers.

### 6. Explainability with SHAP
SHAP values show how each feature pushes a prediction toward default or non-default.

### 7. Explainability with LIME
LIME builds a local surrogate explanation around a single customer record.

## Advantages

- End-to-end project structure suitable for final-year submission.
- Clear model comparison rather than relying on a single algorithm.
- More reliable probability scores because calibration is applied after model selection.
- Dynamic risk bands tuned using validation data and business cost.
- Transparent, human-readable explanations for each prediction.
- Streamlit UI makes the project easy to demonstrate in viva or interview.

## Limitations

- The dataset is binary, so the three risk bands are derived from default probability thresholds.
- Calibration improves probability reliability, but it still depends on the quality of the training data.
- Threshold tuning is based on validation data and may shift if the data distribution changes.
- Explanations reflect model behavior, not guaranteed real-world causality.
- The project depends on external packages such as SHAP, LIME, and XGBoost.

## Future Enhancements

1. Add cross-validation and hyperparameter tuning.
2. Add fairness checks for sensitive features.
3. Add batch PDF export for multiple customers.
4. Deploy the app on Streamlit Community Cloud, Azure, or Docker.
5. Add API support using FastAPI or Flask.

## File-by-File Code Guide

### src/data_preprocessing.py
Handles dataset download, loading, cleaning, invalid category fixing, missing value handling, train-test split, and feature scaling.

### src/model_training.py
Trains the three requested models, calculates evaluation metrics, calibrates the best model with sigmoid and isotonic methods, compares calibration quality, and saves both the original and calibrated artifacts.

### src/prediction.py
Loads the calibrated model artifact, prepares a customer row, predicts calibrated default probability, and converts it to a risk label.

### src/explainability.py
Produces SHAP importance, SHAP local explanations, LIME explanations, and human-readable reason statements.

### app.py
Runs the Streamlit user interface for home, prediction, calibration comparison, explanation, and dashboard views.

## How to Run the Project in VS Code

### 1. Open the workspace
Open the folder `e:\COMPREHENSION` in VS Code.

### 2. Create a virtual environment
Open the VS Code terminal and run:

```bash
python -m venv .venv
```

### 3. Activate the virtual environment
On Windows CMD:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Train the model and generate artifacts

```bash
python -m src.model_training
```

This creates:

- models/credit_risk_artifacts.joblib
- models/calibrated_model.pkl
- reports/model_metrics.json
- reports/model_comparison.csv
- reports/calibration_comparison.csv
- models/risk_thresholds.json
- data/processed/credit_risk_cleaned.csv

### 6. Run the Streamlit app

```bash
streamlit run app.py
```

If the model artifacts do not exist, the app will train the models automatically on first launch.

## Sample Input

```json
{
  "LIMIT_BAL": 200000,
  "SEX": 2,
  "EDUCATION": 2,
  "MARRIAGE": 1,
  "AGE": 35,
  "PAY_0": 0,
  "PAY_2": 0,
  "PAY_3": 0,
  "PAY_4": 0,
  "PAY_5": 0,
  "PAY_6": 0,
  "BILL_AMT1": 45000,
  "BILL_AMT2": 42000,
  "BILL_AMT3": 39000,
  "BILL_AMT4": 35000,
  "BILL_AMT5": 30000,
  "BILL_AMT6": 25000,
  "PAY_AMT1": 5000,
  "PAY_AMT2": 5000,
  "PAY_AMT3": 4000,
  "PAY_AMT4": 4000,
  "PAY_AMT5": 3000,
  "PAY_AMT6": 3000
}
```

## Expected Output

The exact probability depends on the trained model, but a clean payment history usually produces a low or medium default probability. The app will display:

- Calibrated Default Probability
- Non-Default Probability
- Risk Level
- Tuned Thresholds
- Threshold Explanation
- Reliability Note
- Top Reasons for the Prediction
- SHAP and LIME explanations
- Download Explainability Report button

## Example Output

- Calibrated Default Probability: 12.84%
- Risk Level: Low Risk
- Tuned Thresholds: Low/Medium = 24%, Medium/High = 62%
- Threshold Explanation: Probability is below the tuned low/medium cutoff, so the customer is Low Risk.
- Reliability Note: Calibration method: Isotonic Calibration. Brier Score: 0.1324, Log Loss: 0.4018.
- Top reasons: low repayment delays, higher payment history stability, and better credit limit behavior.

## Sample PDF Report Structure

1. Project title and report timestamp
2. Customer input details
3. Calibrated default probability and tuned risk category
4. Threshold values and band explanation
5. SHAP top feature explanations and SHAP bar chart
6. LIME top feature explanations and LIME table
7. Human-readable reason summary
8. Final recommendation

## Risk Category Rules

The system uses tuned thresholds from models/risk_thresholds.json when available. If the file is missing, it falls back to fixed cutoffs:

- 0% to 30%: Low Risk
- 31% to 70%: Medium Risk
- 71% to 100%: High Risk

## Final-Year Report Content

### Feature Description
The project includes Threshold Tuning for Dynamic Low, Medium, and High Credit Risk Bands. It searches two cutoffs (low-to-medium and medium-to-high) using validation data and selects the pair that minimizes business cost while preserving recall for high-risk customers.

The project also includes Model Explainability Export as PDF. Each customer prediction can be exported into a report that contains SHAP and LIME explanations, calibrated probability, tuned risk band, and a final recommendation.

### Need for Threshold Tuning
Fixed thresholds assume that the probability distribution is stable across time. In real banking portfolios, risk distributions shift, so a static cutoff can under-detect risky borrowers or over-reject safe customers. Threshold tuning adapts the decision bands to the current dataset.

### Need for Explainability Export
Credit risk decisions often require an auditable report. Exporting SHAP and LIME results as PDF provides a structured document that can be shared with managers, compliance teams, or reviewers.

### Working Methodology
1. Train and calibrate the best model.
2. Split data into train, validation, and test sets.
3. Use calibrated probabilities on validation data.
4. Search multiple threshold pairs.
5. Compute high-risk precision, recall, F1-score, and business cost.
6. Choose the pair with the lowest cost and strong high-risk recall.
7. Save thresholds to models/risk_thresholds.json and use them in prediction.
8. Generate a PDF report with SHAP and LIME visuals after each prediction.

### Evaluation Metrics
- High-risk Precision, Recall, and F1-score
- Business Cost using weighted False Negatives and False Positives
- Confusion Matrix comparison for fixed vs tuned thresholds

### Advantages
- Dynamic, business-aware risk bands
- Lower approval risk by reducing high-cost false negatives
- Better alignment with calibrated probabilities
- Downloadable PDF explainability reports for compliance and review

### Limitations
- Thresholds can drift if the portfolio changes significantly
- Requires a validation set to tune cutoffs
- Cost weights must be decided by domain experts
- PDF reports are generated per customer and may take a few seconds on low-end machines

### Future Enhancement
- Add batch PDF export for a list of customers
- Add digital signatures or watermarks for compliance

## Viva Questions and Answers

### 1. What is the goal of this project?
To predict the likelihood of credit default and explain the prediction using SHAP and LIME.

### 2. Why did you use the UCI dataset?
It is a widely used public benchmark dataset for credit default prediction and is suitable for classification research.

### 3. Why is explainability important in banking?
Banks need interpretable reasons for credit decisions for trust, compliance, and human review.

### 4. What is SHAP?
SHAP is a feature attribution method based on Shapley values that explains how each feature contributes to a model prediction.

### 5. What is LIME?
LIME creates a simple local surrogate model around a single prediction to explain that one instance.

### 6. Why did you compare multiple models?
Comparing models helps select the best-performing algorithm instead of assuming one model is best.

### 7. Why did you use ROC-AUC?
ROC-AUC measures how well the model separates default and non-default customers across thresholds.

### 8. What is probability calibration?
It is a way to make the model’s probability output more trustworthy and better aligned with real-world outcomes.

### 9. Why is calibration important in credit risk?
Credit decisions often use the score itself, so an uncalibrated probability can mislead reviewers or automated systems.

### 10. What is the difference between global and local explanation?
Global explanation describes model behavior across the full dataset, while local explanation describes one customer record.

### 11. Why did you use both sigmoid and isotonic calibration?
Because they are two standard methods; sigmoid is simple and stable, while isotonic can capture more flexible probability patterns.

### 12. What is the best model in this project?
The best model is selected automatically based on the evaluation metrics, especially ROC-AUC, during training.

### 13. What makes the calibrated probability better than the raw probability?
It is selected using Brier Score and Log Loss, which measure how reliable and well-calibrated the probability estimates are.

### 14. Why did you add threshold tuning?
Fixed thresholds are not stable across portfolios. Threshold tuning adapts the Low/Medium/High cutoffs using validation data and business cost.

### 15. How do you choose the best thresholds?
The system evaluates many threshold pairs and selects the pair that minimizes business cost while keeping high-risk recall and F1-score strong.

### 16. What is the business cost rule used here?
False negatives (risky customers approved) carry a higher cost than false positives (safe customers reviewed), which matches typical credit risk policy.

### 17. Why is explainability export useful?
It provides a permanent, auditable document that explains the decision using SHAP and LIME, which helps compliance teams and reviewers.

### 18. What does the PDF report contain?
Project title, customer inputs, calibrated default probability, tuned risk band, SHAP and LIME explanations, a summary, timestamp, and final recommendation.

## Submission Value

This project is suitable for final-year submission because it includes data science, machine learning, explainable AI, model comparison, artifact saving, and a complete interactive web application.
