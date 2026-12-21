import pandas as pd

df = pd.read_csv(
    r"C:\Users\gajen\OneDrive\Desktop\Customer Churn Prediction\DataSet\cleaned_customer_churn.csv"
)

print(df.columns.tolist())