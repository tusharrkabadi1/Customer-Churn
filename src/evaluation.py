
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


# --------------------------------------------------
# FOLDERS AND MODEL FILES
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)

model_files = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "Gradient Boosting": "gradient_boosting.pkl",
    "XGBoost": "xgboost.pkl"
}


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv("data/processed/cleaned_customer_churn.csv")

X = df.drop(columns=["Churn"])
y = df["Churn"]


# Recreate the exact same split used in training
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)


# --------------------------------------------------
# LOAD VALIDATION THRESHOLDS
# --------------------------------------------------

with open("models/decision_thresholds.json", "r") as file:
    decision_thresholds = json.load(file)


# --------------------------------------------------
# EVALUATE ALL MODELS
# --------------------------------------------------

results = []
confusion_matrices = {}

for name, filename in model_files.items():

    print(f"\nEvaluating {name}...")

    model = joblib.load(f"models/{filename}")

    threshold = decision_thresholds[name]

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "PR-AUC": average_precision_score(y_test, probabilities)
    }

    results.append(metrics)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    confusion_matrices[name] = cm.tolist()

    print(f"Threshold: {threshold:.4f}")
    print(f"Accuracy: {metrics['Accuracy']:.4f}")
    print(f"Precision: {metrics['Precision']:.4f}")
    print(f"Recall: {metrics['Recall']:.4f}")
    print(f"F1 Score: {metrics['F1 Score']:.4f}")
    print(f"ROC-AUC: {metrics['ROC-AUC']:.4f}")
    print(f"PR-AUC: {metrics['PR-AUC']:.4f}")
    print("Confusion Matrix:")
    print(cm)


# --------------------------------------------------
# SAVE TEST RESULTS
# --------------------------------------------------

test_results = pd.DataFrame(results)

test_results.to_csv(
    "reports/test_metrics.csv",
    index=False
)


# --------------------------------------------------
# SAVE CONFUSION MATRICES
# --------------------------------------------------

with open("reports/confusion_matrices.json", "w") as file:
    json.dump(confusion_matrices, file, indent=4)


# --------------------------------------------------
# DISPLAY FINAL RESULTS
# --------------------------------------------------

print("\n========== FINAL TEST RESULTS ==========")

print(
    test_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nAll model evaluations completed.")
