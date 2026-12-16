
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/processed/cleaned_customer_churn.csv"

df = pd.read_csv(DATA_PATH)

# Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

# First split: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Second split: 15% validation, 15% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("TRAINING SET:", X_train.shape)
print("VALIDATION SET:", X_val.shape)
print("TESTING SET:", X_test.shape)

print("\nTarget distribution:")
print("Training:")
print(y_train.value_counts())

print("\nValidation:")
print(y_val.value_counts())

print("\nTesting:")
print(y_test.value_counts())

print("\nData splitting completed!")
