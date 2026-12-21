import joblib

features = joblib.load(
    r"C:\Users\gajen\OneDrive\Desktop\Customer Churn Prediction\models\feature_names.pkl"
)

print("Total Features:", len(features))
print()

for feature in features:
    print(feature)