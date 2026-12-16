
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)

from xgboost import XGBClassifier

from src.pipeline import preprocessor


# --------------------------------------------------
# CREATE REQUIRED FOLDERS
# --------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

df = pd.read_csv("data/processed/cleaned_customer_churn.csv")

X = df.drop(columns=["Churn"])
y = df["Churn"]


# --------------------------------------------------
# TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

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
# DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=400,
        max_depth=12,
        min_samples_split=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}


# --------------------------------------------------
# MODEL FILE NAMES
# --------------------------------------------------

model_files = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "Gradient Boosting": "gradient_boosting.pkl",
    "XGBoost": "xgboost.pkl"
}


# --------------------------------------------------
# TRAIN ALL MODELS
# --------------------------------------------------

results = []
decision_thresholds = {}

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    # Save individual trained model
    model_path = f"models/{model_files[name]}"
    joblib.dump(pipeline, model_path)

    # Validation probabilities
    probabilities = pipeline.predict_proba(X_val)[:, 1]

    # Validation threshold optimization
    precision_values, recall_values, thresholds = (
        precision_recall_curve(y_val, probabilities)
    )

    f1_values = (
        2 * precision_values[:-1] * recall_values[:-1]
        / (
            precision_values[:-1]
            + recall_values[:-1]
            + 1e-10
        )
    )

    best_index = int(np.argmax(f1_values))
    best_threshold = float(thresholds[best_index])

    decision_thresholds[name] = best_threshold

    # Validation predictions at default threshold 0.5
    predictions = (probabilities >= 0.5).astype(int)

    result = {
        "Model": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_val, probabilities),
        "PR-AUC": average_precision_score(y_val, probabilities)
    }

    results.append(result)

    print(f"Validation PR-AUC: {result['PR-AUC']:.4f}")
    print(f"Selected threshold: {best_threshold:.4f}")


# --------------------------------------------------
# SAVE VALIDATION RESULTS
# --------------------------------------------------

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="PR-AUC",
    ascending=False
)

comparison.to_csv(
    "reports/model_comparison.csv",
    index=False
)


# --------------------------------------------------
# SAVE DECISION THRESHOLDS
# --------------------------------------------------

with open("models/decision_thresholds.json", "w") as file:
    json.dump(decision_thresholds, file, indent=4)


# --------------------------------------------------
# SAVE BEST MODEL
# --------------------------------------------------

best_model_name = comparison.iloc[0]["Model"]
best_model = joblib.load(
    f"models/{model_files[best_model_name]}"
)

joblib.dump(best_model, "models/best_model.pkl")

with open("models/best_model_name.txt", "w") as file:
    file.write(best_model_name)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n========== VALIDATION MODEL COMPARISON ==========")

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nBEST MODEL:", best_model_name)
print("All four models saved successfully.")
