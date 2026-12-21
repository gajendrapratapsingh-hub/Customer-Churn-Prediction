import pandas as pd
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score

# ==========================================
# Load Training & Testing Data
# ==========================================

project_path = r"C:\Users\gajen\OneDrive\Desktop\Customer Churn Prediction"

processed_path = os.path.join(project_path, "processed_data")

X_train = pd.read_csv(os.path.join(processed_path, "X_train.csv"))
X_test = pd.read_csv(os.path.join(processed_path, "X_test.csv"))

y_train = pd.read_csv(os.path.join(processed_path, "y_train.csv")).squeeze()
y_test = pd.read_csv(os.path.join(processed_path, "y_test.csv")).squeeze()

print("Training Data Loaded Successfully")

# ==========================================
# Create Models
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        eval_metric="logloss",
        random_state=42
    )

}

# ==========================================
# Train Models
# ==========================================

results = []

best_model = None
best_accuracy = 0

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(y_test, prediction)

    print(f"{name} Accuracy : {accuracy:.4f}")

    results.append([name, accuracy])

    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_model = model

# ==========================================
# Save Best Model
# ==========================================

models_folder = os.path.join(project_path, "models")

os.makedirs(models_folder, exist_ok=True)

joblib.dump(best_model, os.path.join(models_folder, "best_model.pkl"))

print("\nBest Model Saved Successfully")

# ==========================================
# Save Results
# ==========================================

results_folder = os.path.join(project_path, "results")

os.makedirs(results_folder, exist_ok=True)

results_df = pd.DataFrame(
    results,
    columns=["Model", "Accuracy"]
)

results_df.to_csv(
    os.path.join(results_folder, "model_results.csv"),
    index=False
)

print("\nModel Comparison")

print(results_df)

print("\nBest Accuracy :", round(best_accuracy * 100, 2), "%")

print("\n====================================")
print("MODEL TRAINING COMPLETED")
print("====================================")