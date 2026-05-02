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

