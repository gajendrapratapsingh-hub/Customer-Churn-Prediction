import pandas as pd
import os

# ===========================================
# Load Dataset
# ===========================================

file_path = r"C:\Users\gajen\OneDrive\Desktop\Customer Churn Prediction\DataSet\WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

print("Original Dataset Shape:", df.shape)

# ===========================================
# Check Missing Values
# ===========================================

print("\nMissing Values:")
print(df.isnull().sum())

# ===========================================
# Remove Duplicate Rows
# ===========================================

duplicates = df.duplicated().sum()
print(f"\nDuplicate Rows: {duplicates}")

df.drop_duplicates(inplace=True)

# ===========================================
# Convert TotalCharges to Numeric
# ===========================================

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Fill missing values

df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# ===========================================
# Check Data Types
# ===========================================

print("\nData Types:")
print(df.dtypes)

# ===========================================
# Final Dataset Information
# ===========================================

print("\nDataset Shape After Cleaning:", df.shape)

print("\nFirst Five Rows:")

print(df.head())

# ===========================================
# Save Cleaned Dataset
# ===========================================

save_path = r"C:\Users\gajen\OneDrive\Desktop\Customer Churn Prediction\DataSet\cleaned_customer_churn.csv"

df.to_csv(save_path, index=False)

print("\n===================================")
print("Cleaned Dataset Saved Successfully")
print("Location:")
print(save_path)
print("===================================")