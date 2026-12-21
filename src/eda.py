import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# Load Cleaned Dataset
# ==========================================

file_path = r"C:\Users\gajen\OneDrive\Desktop\Customer Churn Prediction\DataSet\cleaned_customer_churn.csv"

df = pd.read_csv(file_path)

print("Dataset Loaded Successfully")
print(df.head())

# ==========================================
# Create Graph Folder
# ==========================================

graph_folder = r"C:\Users\gajen\OneDrive\Desktop\Customer Churn Prediction\graphs"
os.makedirs(graph_folder, exist_ok=True)

sns.set_style("whitegrid")

# ==========================================
# Helper Function
# ==========================================

def save_show(filename):
    plt.tight_layout()
    plt.savefig(os.path.join(graph_folder, filename))
    plt.show()
    plt.close()

# ==========================================
# Graph 1 : Churn Distribution
# ==========================================

plt.figure(figsize=(6,5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
save_show("graph1_churn_distribution.png")

# ==========================================
# Graph 2 : Gender vs Churn
# ==========================================

plt.figure(figsize=(6,5))
sns.countplot(data=df, x="gender", hue="Churn")
plt.title("Gender vs Churn")
save_show("graph2_gender_vs_churn.png")

# ==========================================
# Graph 3 : Senior Citizen vs Churn
# ==========================================

plt.figure(figsize=(6,5))
sns.countplot(data=df, x="SeniorCitizen", hue="Churn")
plt.title("Senior Citizen vs Churn")
save_show("graph3_seniorcitizen_vs_churn.png")

# ==========================================
# Graph 4 : Contract Type vs Churn
# ==========================================

plt.figure(figsize=(8,5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Contract Type vs Churn")
plt.xticks(rotation=15)
save_show("graph4_contract_vs_churn.png")

# ==========================================
# Graph 5 : Internet Service vs Churn
# ==========================================

plt.figure(figsize=(8,5))
sns.countplot(data=df, x="InternetService", hue="Churn")
plt.title("Internet Service vs Churn")
save_show("graph5_internet_vs_churn.png")

# ==========================================
# Graph 6 : Payment Method vs Churn
# ==========================================

plt.figure(figsize=(10,5))
sns.countplot(data=df, x="PaymentMethod", hue="Churn")
plt.title("Payment Method vs Churn")
plt.xticks(rotation=25)
save_show("graph6_payment_vs_churn.png")

# ==========================================
# Graph 7 : Monthly Charges Distribution
# ==========================================

plt.figure(figsize=(8,5))
sns.histplot(df["MonthlyCharges"], bins=30, kde=True)
plt.title("Monthly Charges Distribution")
save_show("graph7_monthlycharges.png")

# ==========================================
# Graph 8 : Tenure Distribution
# ==========================================

plt.figure(figsize=(8,5))
sns.histplot(df["tenure"], bins=30, kde=True)
plt.title("Customer Tenure Distribution")
save_show("graph8_tenure.png")

# ==========================================
# Graph 9 : Monthly Charges vs Churn
# ==========================================

plt.figure(figsize=(8,5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Churn")
save_show("graph9_monthlycharges_vs_churn.png")

# ==========================================
# Graph 10 : Correlation Heatmap
# ==========================================

numeric_df = df.select_dtypes(include=["int64", "float64"])

plt.figure(figsize=(10,8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
save_show("graph10_heatmap.png")

print("\n======================================")
print("All 10 graphs generated successfully!")
print(f"Graphs saved in:\n{graph_folder}")
print("======================================")