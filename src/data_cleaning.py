import pandas as pd

# Load dataset
df = pd.read_csv(r"C:\Users\gajen\OneDrive\Desktop\Customer Churn Prediction\DataSet\WA_Fn-UseC_-Telco-Customer-Churn.csv")

# ==============================
# Display initial information
# ==============================

print("Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

# ==============================
# Clean TotalCharges column
# ==============================

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("\nMissing Values After Conversion:")
print(df["TotalCharges"].isnull().sum())

# Fill missing values with median
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

# ==============================
# Remove duplicate rows
# ==============================

df.drop_duplicates(inplace=True)

# ==============================
# Verify cleaning
# ==============================

print("\nDataset Shape After Cleaning:", df.shape)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nDuplicate Rows After Cleaning:", df.duplicated().sum())

print("\nData Types:")
print(df.dtypes)

# ==============================
# Save cleaned dataset
# ==============================

df.to_csv(r"C:\Users\gajen\OneDrive\Desktop\Customer Churn Prediction\DataSet\cleaned_customer_churn.csv", index=False)

print("\nCleaned dataset saved successfully!")