
import pandas as pd

# Load dataset
DATA_PATH = r"C:/Users/tusha/Desktop/ML-AI-Portfolio/customer-churn-prediction/data/raw/customer_churn.csv"

df = pd.read_csv(DATA_PATH)

# Basic dataset information
print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)

print("\n========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== COLUMN INFORMATION ==========")
df.info()

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())

print("\n========== CHURN DISTRIBUTION ==========")
print(df["Churn"].value_counts())

print("\n========== CHURN PERCENTAGE ==========")
print(df["Churn"].value_counts(normalize=True) * 100)

print("\n========== NUMERICAL SUMMARY ==========")
print(df.describe())
