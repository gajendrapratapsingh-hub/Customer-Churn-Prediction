import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split

# =====================================================
# Project Paths
# =====================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "DataSet",
    "cleaned_customer_churn.csv"
)

PROCESSED_PATH = os.path.join(BASE_DIR, "processed_data")
MODELS_PATH = os.path.join(BASE_DIR, "models")

os.makedirs(PROCESSED_PATH, exist_ok=True)
os.makedirs(MODELS_PATH, exist_ok=True)

# =====================================================
# Load Dataset
# =====================================================

df = pd.read_csv(DATASET_PATH)

print("=" * 60)
print("DATASET LOADED SUCCESSFULLY")
print("=" * 60)

print(df.head())

# =====================================================
# Remove customerID
# =====================================================

if "customerID" in df.columns:
    df.drop(columns=["customerID"], inplace=True)

# =====================================================
# Convert TotalCharges
# =====================================================

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df["TotalCharges"].fillna(
    df["TotalCharges"].median(),
    inplace=True
)

# =====================================================
# Convert Target Variable
# =====================================================

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# =====================================================
# One Hot Encoding
# =====================================================

categorical_columns = df.select_dtypes(include="object").columns.tolist()

print("\nCategorical Columns")

print(categorical_columns)

df = pd.get_dummies(
    df,
    columns=categorical_columns,
    drop_first=True,
    dtype=int
)

print("\nDataset Shape After Encoding")

print(df.shape)

# =====================================================
# Features and Target
# =====================================================

X = df.drop("Churn", axis=1)

y = df["Churn"]

print("\nTotal Features :", len(X.columns))

print("\nFeature List\n")

for feature in X.columns:
    print(feature)

# =====================================================
# Train Test Split
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# =====================================================
# Save Processed Data
# =====================================================

X_train.to_csv(
    os.path.join(PROCESSED_PATH, "X_train.csv"),
    index=False
)

X_test.to_csv(
    os.path.join(PROCESSED_PATH, "X_test.csv"),
    index=False
)

y_train.to_csv(
    os.path.join(PROCESSED_PATH, "y_train.csv"),
    index=False
)

y_test.to_csv(
    os.path.join(PROCESSED_PATH, "y_test.csv"),
    index=False
)

# =====================================================
# Save Feature Names
# =====================================================

joblib.dump(
    X.columns.tolist(),
    os.path.join(
        MODELS_PATH,
        "feature_names.pkl"
    )
)

print("\nFeature Names Saved Successfully")

# =====================================================
# Completed
# =====================================================

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nTraining Shape :", X_train.shape)
print("Testing Shape :", X_test.shape)

print("\nFiles Saved Successfully")

print("\nprocessed_data")
print("   X_train.csv")
print("   X_test.csv")
print("   y_train.csv")
print("   y_test.csv")

print("\nmodels")
print("   feature_names.pkl")