import os
import joblib
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="ChurnGuard AI | Customer Retention",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "models", "feature_names.pkl")

# =========================================================
# THEME / CSS
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #0b1020;
        --panel: #121a2e;
        --panel-2: #17223b;
        --line: rgba(148, 163, 184, .18);
        --muted: #a9b7d0;
        --blue: #6d8cff;
        --purple: #a78bfa;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 10% 0%, rgba(70, 94, 190, .16), transparent 36%),
            radial-gradient(ellipse at 95% 10%, rgba(139, 92, 246, .12), transparent 30%),
            var(--bg);
        color: #f4f7ff;
        font-family: 'DM Sans', sans-serif;
    }
    h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1450px; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111a30 0%, #0e1426 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: #eef3ff; }
    .brand {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.45rem; font-weight: 700; letter-spacing: -.04em;
    }
    .brand span { color: #8ea5ff; }
    .eyebrow {
        color: #9eafff; text-transform: uppercase; letter-spacing: .16em;
        font-size: .76rem; font-weight: 700;
    }
    .hero {
        padding: 2.5rem 2.6rem;
        border: 1px solid rgba(151, 167, 255, .26);
        border-radius: 26px;
        background: linear-gradient(125deg, rgba(44, 61, 119, .72), rgba(42, 31, 83, .72) 58%, rgba(17, 28, 53, .92));
        box-shadow: 0 24px 70px rgba(0,0,0,.18);
        position: relative; overflow: hidden;
    }
    .hero:after {
        content: ""; position: absolute; width: 250px; height: 250px; right: -60px; top: -95px;
        border-radius: 50%; border: 1px solid rgba(255,255,255,.15);
        box-shadow: 0 0 0 28px rgba(255,255,255,.025), 0 0 0 58px rgba(255,255,255,.02);
    }
    .hero h1 { font-size: clamp(2.2rem, 4vw, 3.6rem); line-height: 1.08; margin: .6rem 0 1rem; }
    .hero p { color: #d2dcf7; font-size: 1.08rem; max-width: 760px; line-height: 1.7; }
    .metric-card {
        background: linear-gradient(145deg, rgba(23,34,59,.96), rgba(17,26,46,.96));
        border: 1px solid var(--line); border-radius: 18px;
        padding: 1.15rem 1.25rem; min-height: 125px;
    }
    .metric-label { color: var(--muted); font-size: .86rem; }
    .metric-value { font-family: 'Space Grotesk', sans-serif; font-size: 1.8rem; font-weight: 700; margin-top: .25rem; }
    .metric-note { color: #91a6d6; font-size: .78rem; margin-top: .2rem; }
    .section-card {
        background: rgba(18,26,46,.8); border: 1px solid var(--line);
        border-radius: 20px; padding: 1.25rem 1.4rem;
    }
    .muted { color: var(--muted); }
    div.stButton > button {
        border: 1px solid rgba(170,184,255,.35);
        background: linear-gradient(100deg, #6484ff, #8b6cf6);
        color: white; font-weight: 700; border-radius: 12px;
        min-height: 3rem; transition: transform .15s ease, filter .15s ease;
    }
    div.stButton > button:hover { filter: brightness(1.1); transform: translateY(-1px); color: white; }
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
        background: #141e34; border-color: #2b3855; border-radius: 10px;
    }
    [data-testid="stSlider"] [data-baseweb="slider"] { padding-top: .4rem; }
    hr { border-color: var(--line); }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# LOAD MODEL SAFELY
# =========================================================
@st.cache_resource
def load_assets():
    model_obj = joblib.load(MODEL_PATH)
    feature_cols = joblib.load(FEATURE_PATH)
    return model_obj, list(feature_cols)

try:
    if not os.path.exists(MODEL_PATH) or not os.path.exists(FEATURE_PATH):
        st.error(
            "Model files were not found. Please make sure these files exist:\n\n"
            "`models/best_model.pkl` and `models/feature_names.pkl`"
        )
        st.stop()
    model, feature_names = load_assets()
except Exception as exc:
    st.error(f"Could not load the model files: {exc}")
    st.stop()

# =========================================================
# SESSION STATE / SIDEBAR NAVIGATION
# =========================================================
if "page" not in st.session_state:
    st.session_state.page = "Welcome"

def go_to(page_name):
    st.session_state.page = page_name

with st.sidebar:
    st.markdown('<div style="font-size:2.3rem">✦</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand">Churn<span>Guard</span> AI</div>', unsafe_allow_html=True)
    st.caption("CUSTOMER RETENTION INTELLIGENCE")
    st.markdown("---")
    nav_options = ["Welcome", "Overview", "Predict Churn", "About Model"]
    current_index = nav_options.index(st.session_state.page) if st.session_state.page in nav_options else 0
    selected_page = st.radio(
        "NAVIGATION",
        nav_options,
        index=current_index,
        format_func=lambda x: {
            "Welcome": "✦  Welcome",
            "Overview": "▦  Overview",
            "Predict Churn": "◎  Predict Churn",
            "About Model": "ⓘ  About Model",
        }[x],
    )
    if selected_page != st.session_state.page:
        st.session_state.page = selected_page
        st.rerun()
    st.markdown("---")
    st.markdown("**PROJECT SNAPSHOT**")
    st.markdown(
        "<div class='muted' style='font-size:.9rem;line-height:1.8'>"
        "Model · Logistic Regression<br>Dataset · Telco Customer Churn<br>"
        "Stack · Python + Scikit-learn + Streamlit"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.success("Prediction engine loaded")

# =========================================================
# WELCOME PAGE
# =========================================================
if st.session_state.page == "Welcome":
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">AI-POWERED CUSTOMER INTELLIGENCE</div>
            <h1>Keep your customers.<br><span style="color:#aebcff">Grow your business.</span></h1>
            <p>
                Welcome to ChurnGuard AI — a customer churn prediction experience that helps
                you identify customers who may leave, understand risk signals, and take
                thoughtful action to improve retention.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    a, b, c = st.columns(3)
    with a:
        st.markdown("<div class='metric-card'><div class='metric-label'>01 · UNDERSTAND</div><div class='metric-value'>Customer signals</div><div class='metric-note'>Explore tenure, services and billing patterns.</div></div>", unsafe_allow_html=True)
    with b:
        st.markdown("<div class='metric-card'><div class='metric-label'>02 · PREDICT</div><div class='metric-value'>Churn risk</div><div class='metric-note'>Use your trained ML model to estimate churn.</div></div>", unsafe_allow_html=True)
    with c:
        st.markdown("<div class='metric-card'><div class='metric-label'>03 · RETAIN</div><div class='metric-value'>Take action</div><div class='metric-note'>Turn predictions into customer-retention ideas.</div></div>", unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("### Your customer retention workspace")
        st.markdown(
            "Use the prediction tool to enter a customer's profile and service details. "
            "ChurnGuard AI will return the model's prediction and, when available, the "
            "estimated probability of churn."
        )
        st.button("Get started  →", use_container_width=True, on_click=go_to, args=("Overview",))
    with right:
        st.markdown(
            """
            <div class="section-card">
                <div class="eyebrow">BUILT FOR INSIGHT</div>
                <h3>From customer data to better decisions</h3>
                <p class="muted">A simple workflow for exploring customer risk — with a machine-learning model at its core.</p>
                <hr>
                <div>✦ &nbsp; Customer profile inputs</div><br>
                <div>✦ &nbsp; Churn prediction and probability</div><br>
                <div>✦ &nbsp; Clear, actionable retention suggestions</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# =========================================================
# OVERVIEW PAGE
# =========================================================
elif st.session_state.page == "Overview":
    st.markdown('<div class="eyebrow">WORKSPACE / OVERVIEW</div>', unsafe_allow_html=True)
    st.title("Customer Retention Overview")
    st.markdown("A quick guide to what this application can do.")
    k1, k2, k3, k4 = st.columns(4)
    metrics = [
        ("MODEL TYPE", "Classification", "Predicts stay vs. churn"),
        ("ALGORITHM", "Logistic Regression", "Loaded from your model file"),
        ("INPUT FEATURES", str(len(feature_names)), "Features expected by model"),
        ("OUTPUT", "Churn / Stay", "Based on trained model"),
    ]
    for col, (label, value, note) in zip([k1, k2, k3, k4], metrics):
        with col:
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>{label}</div>"
                f"<div class='metric-value' style='font-size:1.35rem'>{value}</div>"
                f"<div class='metric-note'>{note}</div></div>",
                unsafe_allow_html=True,
            )
    st.write("")
    x, y = st.columns([1.15, 1])
    with x:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("How it works")
        st.markdown("**1. Enter customer details**  \nChoose demographic, service, contract and billing information.")
        st.markdown("**2. Run the prediction**  \nThe inputs are arranged into the feature columns expected by your saved model.")
        st.markdown("**3. Review the result**  \nSee whether the model predicts churn or staying, plus probability when supported.")
        st.markdown("</div>", unsafe_allow_html=True)
    with y:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Why churn prediction matters")
        st.markdown(
            "Customer churn can increase acquisition costs and reduce recurring revenue. "
            "A churn model can help teams prioritize follow-up, review service issues, and "
            "test retention offers. Predictions are estimates, not guarantees."
        )
        st.markdown("</div>", unsafe_allow_html=True)
    st.write("")
    st.button("Open prediction form  →", use_container_width=True, on_click=go_to, args=("Predict Churn",))

# =========================================================
# PREDICTION PAGE
# =========================================================
elif st.session_state.page == "Predict Churn":
    st.markdown('<div class="eyebrow">WORKSPACE / PREDICTION</div>', unsafe_allow_html=True)
    st.title("Predict Customer Churn")
    st.markdown("Enter the customer's details below, then run the model.")
    st.info("Tip: use the customer's actual service and billing information for the most meaningful estimate.")

    with st.form("churn_prediction_form"):
        left, right = st.columns(2)
        with left:
            st.markdown("### 👤 Customer information")
            gender = st.selectbox("Gender", ["Male", "Female"])
            SeniorCitizen = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            Partner = st.selectbox("Partner", ["Yes", "No"])
            Dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            PhoneService = st.selectbox("Phone service", ["Yes", "No"])
            MultipleLines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
            InternetService = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        with right:
            st.markdown("### 🛡️ Services & billing")
            OnlineSecurity = st.selectbox("Online security", ["Yes", "No", "No internet service"])
            OnlineBackup = st.selectbox("Online backup", ["Yes", "No", "No internet service"])
            DeviceProtection = st.selectbox("Device protection", ["Yes", "No", "No internet service"])
            TechSupport = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
            StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            StreamingMovies = st.selectbox("Streaming movies", ["Yes", "No", "No internet service"])
            Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            PaperlessBilling = st.selectbox("Paperless billing", ["Yes", "No"])
            PaymentMethod = st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            MonthlyCharges = st.number_input("Monthly charges (₹ or dataset currency)", min_value=0.0, max_value=150.0, value=70.0, step=1.0)
            TotalCharges = st.number_input("Total charges (dataset currency)", min_value=0.0, max_value=10000.0, value=1000.0, step=10.0)
        submitted = st.form_submit_button("🔍  Predict customer churn", use_container_width=True)

    if submitted:
        # Start with every expected column to preserve the saved feature order.
        input_dict = {col: 0 for col in feature_names}

        # Numeric features
        numeric_values = {
            "SeniorCitizen": SeniorCitizen,
            "tenure": tenure,
            "MonthlyCharges": MonthlyCharges,
            "TotalCharges": TotalCharges,
        }
        for key, value in numeric_values.items():
            if key in input_dict:
                input_dict[key] = value

        # Categorical one-hot mappings. Guard missing columns to avoid KeyErrors
        # if the saved feature list differs slightly from the expected encoding.
        def set_feature(name, value=1):
            if name in input_dict:
                input_dict[name] = value

        if gender == "Male":
            set_feature("gender_Male")
        if Partner == "Yes":
            set_feature("Partner_Yes")
        if Dependents == "Yes":
            set_feature("Dependents_Yes")
        if PhoneService == "Yes":
            set_feature("PhoneService_Yes")
        if PaperlessBilling == "Yes":
            set_feature("PaperlessBilling_Yes")

        if MultipleLines == "Yes":
            set_feature("MultipleLines_Yes")
        elif MultipleLines == "No phone service":
            set_feature("MultipleLines_No phone service")

        if InternetService == "Fiber optic":
            set_feature("InternetService_Fiber optic")
        elif InternetService == "No":
            set_feature("InternetService_No")

        for value, prefix in [
            (OnlineSecurity, "OnlineSecurity"),
            (OnlineBackup, "OnlineBackup"),
            (DeviceProtection, "DeviceProtection"),
            (TechSupport, "TechSupport"),
            (StreamingTV, "StreamingTV"),
            (StreamingMovies, "StreamingMovies"),
        ]:
            if value == "Yes":
                set_feature(f"{prefix}_Yes")
            elif value == "No internet service":
                set_feature(f"{prefix}_No internet service")

        if Contract == "One year":
            set_feature("Contract_One year")
        elif Contract == "Two year":
            set_feature("Contract_Two year")

        if PaymentMethod == "Credit card (automatic)":
            set_feature("PaymentMethod_Credit card (automatic)")
        elif PaymentMethod == "Electronic check":
            set_feature("PaymentMethod_Electronic check")
        elif PaymentMethod == "Mailed check":
            set_feature("PaymentMethod_Mailed check")

        input_data = pd.DataFrame([input_dict], columns=feature_names)

        try:
            prediction = int(model.predict(input_data)[0])
            probabilities = model.predict_proba(input_data)[0] if hasattr(model, "predict_proba") else None

            # Find the probability corresponding to class 1 (churn), if classes are exposed.
            churn_probability = None
            if probabilities is not None:
                classes = list(getattr(model, "classes_", []))
                if 1 in classes:
                    churn_probability = float(probabilities[classes.index(1)]) * 100
                elif "Yes" in classes:
                    churn_probability = float(probabilities[classes.index("Yes")]) * 100
                else:
                    churn_probability = float(probabilities[-1]) * 100

            st.markdown("---")
            st.markdown("## Prediction result")
            result_col, chart_col = st.columns([1, 1.1])
            with result_col:
                if prediction == 1:
                    st.error("⚠️ Model prediction: customer is likely to churn")
                    st.markdown("**Suggested next step:** Review service concerns and consider a relevant retention offer.")
                else:
                    st.success("✅ Model prediction: customer is likely to stay")
                    st.markdown("**Suggested next step:** Continue positive engagement and monitor changes in usage or billing.")
                if churn_probability is not None:
                    st.metric("Estimated churn probability", f"{churn_probability:.1f}%")
                    if churn_probability >= 70:
                        st.warning("High estimated churn probability")
                    elif churn_probability >= 40:
                        st.info("Moderate estimated churn probability")
                    else:
                        st.success("Low estimated churn probability")
                else:
                    st.caption("This model does not expose predict_proba; probability is unavailable.")
            with chart_col:
                if churn_probability is not None:
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=churn_probability,
                        number={"suffix": "%"},
                        title={"text": "Churn probability"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#8296ff"},
                            "steps": [
                                {"range": [0, 40], "color": "#193d3a"},
                                {"range": [40, 70], "color": "#51421f"},
                                {"range": [70, 100], "color": "#512b3a"},
                            ],
                            "threshold": {"line": {"color": "#f4f7ff", "width": 3}, "thickness": 0.75, "value": churn_probability},
                        },
                    ))
                    fig.update_layout(
                        height=300, margin=dict(l=20, r=20, t=55, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        font={"color": "#eef3ff"},
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.markdown("### Model output")
                    st.write("The model returned a class prediction, but no probability score.")
            with st.expander("View the encoded model input"):
                st.dataframe(input_data, use_container_width=True)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.caption("Check that the saved feature names match the preprocessing and model used during training.")

# =========================================================
# ABOUT MODEL PAGE
# =========================================================
elif st.session_state.page == "About Model":
    st.markdown('<div class="eyebrow">PROJECT / MODEL DETAILS</div>', unsafe_allow_html=True)
    st.title("About the Machine Learning Model")
    st.markdown(
        "This app uses a saved classification model to estimate whether a Telco customer may churn."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="section-card">
                <h3>Model details</h3>
                <p><b>Algorithm</b><br>Logistic Regression (as configured in this project)</p>
                <p><b>Problem type</b><br>Binary classification</p>
                <p><b>Target outcomes</b><br>Churn or stay</p>
                <p><b>Input format</b><br>Encoded customer and service features</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="section-card">
                <h3>Important limitations</h3>
                <p>Predictions are estimates and may be wrong. They should support, not replace, business judgment.</p>
                <p>Model quality depends on the training data, preprocessing, and how representative that data is of current customers.</p>
                <p>Risk bands shown in this app are simple UI thresholds, not calibrated business rules.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.write("")
    st.caption(f"Loaded model feature count: {len(feature_names)}")

st.markdown("---")
st.caption("ChurnGuard AI · Customer Churn Prediction · Built with Streamlit and Scikit-learn")