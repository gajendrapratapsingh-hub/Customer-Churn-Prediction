import pandas as pd

df = pd.read_csv(
    r"C:\Users\gajen\OneDrive\Desktop\Customer Churn Prediction\processed_data\X_train.csv"
)

print("Total Features:", len(df.columns))
print()

for col in df.columns:
    print(col)