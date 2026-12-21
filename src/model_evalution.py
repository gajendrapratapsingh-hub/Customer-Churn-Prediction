import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

# ==========================================
# Project Path
# ==========================================

project_path = r"C:\Users\gajen\OneDrive\Desktop\Customer Churn Prediction"

processed_path = os.path.join(project_path, "processed_data")
model_path = os.path.join(project_path, "models")
results_path = os.path.join(project_path, "results")

os.makedirs(results_path, exist_ok=True)

# ==========================================
# Load Dataset
# ==========================================

X_test = pd.read_csv(os.path.join(processed_path, "X_test.csv"))
y_test = pd.read_csv(os.path.join(processed_path, "y_test.csv")).squeeze()

# ==========================================
# Load Model
# ==========================================

model = joblib.load(os.path.join(model_path, "best_model.pkl"))

# ==========================================
# Prediction
# ==========================================

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:,1]

# ==========================================
# Evaluation Metrics
# ==========================================

accuracy = accuracy_score(y_test,y_pred)
precision = precision_score(y_test,y_pred)
recall = recall_score(y_test,y_pred)
f1 = f1_score(y_test,y_pred)

print("\n===============================")
print("MODEL PERFORMANCE")
print("===============================")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nClassification Report\n")
print(classification_report(y_test,y_pred))

# ==========================================
# Save Metrics
# ==========================================

metrics = pd.DataFrame({
    "Metric":["Accuracy","Precision","Recall","F1 Score"],
    "Value":[accuracy,precision,recall,f1]
})

metrics.to_csv(os.path.join(results_path,"evaluation_metrics.csv"),index=False)

# ==========================================
# Confusion Matrix
# ==========================================

cm = confusion_matrix(y_test,y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm,
            annot=True,
            fmt='d',
            cmap="Blues")

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig(os.path.join(results_path,"confusion_matrix.png"))

plt.show()

# ==========================================
# ROC Curve
# ==========================================

fpr,tpr,threshold=roc_curve(y_test,y_prob)

roc_auc=auc(fpr,tpr)

plt.figure(figsize=(6,5))

plt.plot(fpr,tpr,label=f"AUC={roc_auc:.3f}")

plt.plot([0,1],[0,1],'r--')

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.savefig(os.path.join(results_path,"roc_curve.png"))

plt.show()

# ==========================================
# Feature Importance
# ==========================================

if hasattr(model,"feature_importances_"):

    feature_names = X_test.columns

    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature":feature_names,
        "Importance":importance
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    plt.figure(figsize=(10,8))

    sns.barplot(
        data=importance_df.head(15),
        x="Importance",
        y="Feature"
    )

    plt.title("Top 15 Important Features")

    plt.tight_layout()

    plt.savefig(os.path.join(results_path,"feature_importance.png"))

    plt.show()

print("\n====================================")
print("MODEL EVALUATION COMPLETED")
print("====================================")