
import joblib
import pandas as pd

# Load trained model and selected threshold
model = joblib.load("models/best_model.pkl")

with open("models/decision_threshold.txt", "r") as file:
    threshold = float(file.read())


def predict_churn(customer_data):
    # Convert customer information into a DataFrame
    customer_df = pd.DataFrame([customer_data])

    # Predict churn probability
    probability = model.predict_proba(customer_df)[0][1]

    # Apply selected threshold
    prediction = int(probability >= threshold)

    result = {
        "Churn Probability": round(probability * 100, 2),
        "Prediction": "Likely to Churn" if prediction == 1 else "Likely to Stay"
    }

    return result


if __name__ == "__main__":

    # Example customer information
    customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 5,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.50,
        "TotalCharges": 427.50
    }

    result = predict_churn(customer)

    print("\n========== CUSTOMER CHURN PREDICTION ==========")
    print("Churn Probability:", result["Churn Probability"], "%")
    print("Prediction:", result["Prediction"])
