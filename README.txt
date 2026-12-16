# Customer Intelligence Dashboard
### AI-Powered Customer Churn Prediction and Risk Analytics

A machine learning application that predicts customer churn using multiple classification algorithms. It provides an interactive dashboard to explore model performance, estimate customer churn probability, and analyze customer retention risks.

---

## Project Overview

Customer churn occurs when customers discontinue a company's services. Predicting churn helps businesses identify customers who may leave and make better customer-retention decisions.

This project uses the IBM Telco Customer Churn dataset to build and compare multiple machine learning models and provide an interactive prediction dashboard using Streamlit.

## Dashboard Screenshots

## Dashboard Screenshots

### 1. Dashboard Overview
![Dashboard Overview](screenshots/1.PNG)

### 2. Customer Analytics
![Customer Analytics](screenshots/2.PNG)

### 3. Model Performance
![Model Performance](screenshots/3.PNG)

### 4. Model Comparison
![Model Comparison](screenshots/4.PNG)

### 5. Customer Churn Prediction
![Customer Churn Prediction](screenshots/5.PNG)

### 6. Churn Probability
![Churn Probability](screenshots/6.PNG)

### 7. Prediction Results
![Prediction Results](screenshots/7.PNG)

### 8. Prediction History
![Prediction History](screenshots/8.PNG)

### 9. Model Information
![Model Information](screenshots/9.PNG)
## Key Features

- **Customer Churn Prediction:** Estimate the probability that a customer will churn.
- **Multiple ML Models:** Compare four classification algorithms.
- **Model Evaluation:** Analyze Accuracy, Precision, Recall, F1 Score, ROC-AUC and PR-AUC.
- **Interactive Dashboard:** Explore model performance and customer churn distribution.
- **Risk Assessment:** Categorize predictions into Low, Medium and High risk.
- **Prediction History:** View previous predictions during the current app session.
- **CSV Export:** Download prediction history.

## Machine Learning Algorithms

| Algorithm | Description |
|---|---|
| Logistic Regression | Linear classification |
| Random Forest | Ensemble learning using decision trees |
| Gradient Boosting | Sequential boosting algorithm |
| XGBoost | Optimized gradient boosting |

The best model is selected using validation PR-AUC.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Streamlit
- Joblib

## Dataset

**IBM Telco Customer Churn Dataset**

The dataset contains 7,043 customer records and information about:

- Customer demographics
- Account information
- Service subscriptions
- Contract details
- Monthly and total charges
- Customer churn status

## Project Architecture

```text
customer-churn-prediction/
│
├── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── gradient_boosting.pkl
│   ├── xgboost.pkl
│   ├── best_model.pkl
│   └── decision_thresholds.json
│
├── reports/
│   ├── model_comparison.csv
│   ├── test_metrics.csv
│   └── confusion_matrices.json
│
├── src/
│   ├── pipeline.py
│   ├── train.py
│   └── evaluation.py
│
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd customer-churn-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib streamlit joblib xgboost
```

### 4. Train the models

```bash
python -m src.train
```

### 5. Evaluate the models

```bash
python -m src.evaluation
```

### 6. Launch the dashboard

```bash
streamlit run app.py
```

## Model Evaluation

The project evaluates models using:

| Metric | Purpose |
|---|---|
| Accuracy | Overall prediction correctness |
| Precision | Correctness of positive churn predictions |
| Recall | Ability to identify actual churners |
| F1 Score | Balance between precision and recall |
| ROC-AUC | Classification ranking performance |
| PR-AUC | Precision-recall performance |

Individual decision thresholds are optimized using validation data.

## Dashboard Modules

1. **Overview:** Customer statistics, churn distribution and model performance.
2. **Predict Customer:** Enter customer details and generate churn predictions.
3. **Prediction History:** Review and export previous predictions.
4. **About Model:** Explore algorithms, preprocessing and evaluation metrics.

## Skills Demonstrated

- Data preprocessing and feature engineering
- Supervised machine learning
- Classification algorithms
- Model comparison and evaluation
- Hyperparameter configuration
- Decision threshold optimization
- Interactive dashboard development
- Python application development

## Future Improvements

- Add explainable AI using SHAP.
- Deploy the dashboard to Streamlit Community Cloud.
- Add persistent prediction history using a database.
- Introduce customer-level churn insights.
- Develop personalized customer-retention recommendations.

---

**Project:** Customer Intelligence Dashboard  
**Domain:** Machine Learning | Predictive Analytics | Customer Retention  
**Status:** Developed as an ML portfolio project
