
import pandas as pd

DATA_PATH = "data/raw/customer_churn.csv"
OUTPUT_PATH = "data/processed/cleaned_customer_churn.csv"


def clean_data(df):
    # Remove duplicate records
    df = df.drop_duplicates().copy()

    # Remove customer ID (not useful for prediction)
    df = df.drop(columns=["customerID"], errors="ignore")

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # Fill missing numerical values with median
    df["TotalCharges"] = df["TotalCharges"].fillna(
        df["TotalCharges"].median()
    )

    # Convert target variable into numbers
    df["Churn"] = df["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    return df


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)

    print("Before preprocessing:", df.shape)

    df = clean_data(df)

    # Create processed folder if it doesn't exist
    import os
    os.makedirs("data/processed", exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("After preprocessing:", df.shape)
    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nChurn distribution:")
    print(df["Churn"].value_counts())

    print("\nCleaned dataset saved successfully!")
