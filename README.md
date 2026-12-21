# Customer Churn Prediction System

##  Project Overview

The **Customer Churn Prediction System** is a Machine Learning-based application designed to predict whether a customer is likely to leave a telecom service provider. The project uses historical customer data to identify churn patterns and provide insights that can help businesses improve customer retention.

The system uses **Logistic Regression** as its classification algorithm and provides an interactive web-based dashboard developed using **Streamlit**.

##  Objectives

- Predict whether a customer is likely to churn or stay.
- Analyze customer characteristics and behavioral patterns.
- Identify important factors influencing customer churn.
- Help businesses make data-driven customer retention decisions.
- Provide an interactive interface for real-time churn prediction.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computations |
| Scikit-learn | Machine Learning |
| Logistic Regression | Classification algorithm |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Streamlit | Interactive web application |
| Joblib | Model serialization |

##  Project Structure

```text
Customer-Churn-Prediction/
│
├── app.py
├── churn_prediction.py
├── requirements.txt
├── README.md
│
├── dataset/
│   └── Telco-Customer-Churn.csv
│
├── models/
│   └── logistic_model.pkl
│
├── images/
│   └── dashboard.png
│
└── notebooks/
    └── customer_churn_analysis.ipynb
```

*Note: Adjust the structure according to the actual files and folders in your repository.*

## 📊 Dataset Description

The project uses the **Telco Customer Churn Dataset**, which contains customer information related to telecom services, account details, billing, and customer behavior.

Important features include:

- Customer Tenure
- Monthly Charges
- Total Charges
- Contract Type
- Payment Method
- Internet Service
- Online Security
- Tech Support
- Senior Citizen
- Paperless Billing

**Target Variable:** Churn

- Yes – Customer has left the company.
- No – Customer continues using the service.

## Project Workflow

1. **Data Collection:** Load the Telco Customer Churn dataset.
2. **Data Preprocessing:** Handle missing values, convert categorical variables, and prepare the dataset.
3. **Exploratory Data Analysis:** Analyze customer behavior and identify churn patterns.
4. **Feature Engineering:** Transform relevant features into a suitable numerical format.
5. **Model Training:** Train the Logistic Regression classification model.
6. **Model Evaluation:** Evaluate the model using classification metrics.
7. **Model Deployment:** Integrate the trained model into a Streamlit application.
8. **Prediction:** Allow users to enter customer details and predict churn probability.

## Machine Learning Algorithm

### Logistic Regression

Logistic Regression is a supervised machine learning classification algorithm used to predict the probability of a customer belonging to a particular class.

In this project, it classifies customers into two categories:

- Churn (Yes)
- Not Churn (No)

The algorithm uses customer-related features to estimate the probability of churn.

## Model Performance

The Logistic Regression model achieved the following evaluation results:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 80.41% |
| Precision | 65.51% |
| Recall | 55.35% |
| F1-Score | 60.00% |

These metrics help evaluate the model's ability to identify customers who are likely to leave the telecom service.

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd Customer-Churn-Prediction
```

### 3. Install Required Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

### 5. Open the Application

Streamlit will provide a local URL, generally:

```text
http://localhost:8501
```

Open this URL in your web browser.

## 🌟 Key Features

- Interactive Streamlit dashboard.
- Customer churn prediction.
- Machine Learning-based classification.
- Customer data analysis.
- Prediction based on customer attributes.
- Model evaluation using standard classification metrics.
- User-friendly interface.

## 🔮 Future Enhancements

- Implement advanced algorithms such as Random Forest, XGBoost, and Gradient Boosting.
- Integrate explainable AI techniques such as SHAP.
- Add customer segmentation functionality.
- Deploy the application on Streamlit Community Cloud.
- Develop personalized customer retention recommendations.
- Improve prediction performance through hyperparameter tuning.

## 👨‍💻 Author

**Gajendra Pratap Singh**

B.Tech – Computer Science and Engineering  
Specialization: Data Science and Artificial Intelligence

**Areas of Interest:**
- Data Science
- Machine Learning
- Artificial Intelligence
- Predictive Analytics

## 📜 License

This project is developed for educational and academic purposes. You may modify and extend it with appropriate attribution.

---

⭐ **If you find this project useful, consider giving the repository a star!**
