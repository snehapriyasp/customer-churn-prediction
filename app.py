
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Retention AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0b1220, #101b2d);
    color: #f1f5f9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

p, label, span {
    color: #cbd5e1;
}

div[data-testid="stMetric"] {
    background: #172438;
    border: 1px solid #263b53;
    padding: 20px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

div[data-testid="stMetricValue"] {
    color: #5eead4 !important;
}

div.stButton > button {
    background: linear-gradient(90deg, #0d9488, #14b8a6);
    color: white;
    font-size: 18px;
    font-weight: bold;
    border: none;
    border-radius: 12px;
    padding: 14px;
    transition: 0.3s;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #0f766e, #0d9488);
    border: none;
    transform: scale(1.01);
}

div[data-baseweb="select"] > div {
    background-color: #172438;
    border-color: #334155;
    border-radius: 8px;
}

div[data-testid="stNumberInput"] input {
    background-color: #172438;
    color: white;
}

div[data-testid="stSlider"] {
    padding-top: 10px;
}

hr {
    border-color: #263b53;
}

section[data-testid="stSidebar"] {
    background-color: #101b2d;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model_files():
    model = joblib.load("models/random_forest_churn_model.pkl")
    preprocessor = joblib.load("models/churn_preprocessor.pkl")
    return model, preprocessor

model, preprocessor = load_model_files()

# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div style="padding: 15px 0 25px 0;">

<h1 style="font-size: 38px; margin-bottom: 5px;">
📊 Customer Retention AI
</h1>

<p style="font-size: 17px; color: #94a3b8;">
Predict customer churn • Analyze risk • Support retention decisions
</p>

</div>
""", unsafe_allow_html=True)

st.markdown("""
<div style="
background: #172438;
padding: 18px 22px;
border-radius: 12px;
border-left: 5px solid #14b8a6;
margin-bottom: 25px;
">
<strong style="color: #5eead4;">AI-Powered Churn Intelligence</strong>
<p style="margin: 8px 0 0 0;">
Enter customer details to estimate churn probability
and identify the customer's retention risk category.
</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# CUSTOMER INPUT FORM
# ==========================================

st.markdown("## 👤 Customer Profile")

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        SeniorCitizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        Partner = st.selectbox(
            "Has Partner",
            ["Yes", "No"]
        )

        Dependents = st.selectbox(
            "Has Dependents",
            ["Yes", "No"]
        )

        tenure = st.slider(
            "Customer Tenure (Months)",
            0, 72, 12
        )

    with col2:
        PhoneService = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        MultipleLines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        InternetService = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        OnlineSecurity = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        OnlineBackup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        DeviceProtection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

    with col3:
        TechSupport = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        StreamingTV = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        StreamingMovies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        Contract = st.selectbox(
            "Contract Type",
            ["Month-to-month", "One year", "Two year"]
        )

        PaperlessBilling = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        PaymentMethod = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    st.markdown("---")
    st.markdown("## 💳 Billing Information")

    bill1, bill2 = st.columns(2)

    with bill1:
        MonthlyCharges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=1000.0,
            value=70.0,
            step=1.0
        )

    with bill2:
        TotalCharges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=100000.0,
            value=float(tenure * MonthlyCharges),
            step=10.0
        )

    st.markdown("<br>", unsafe_allow_html=True)

    submitted = st.form_submit_button(
        "🔍  ANALYZE CUSTOMER CHURN RISK",
        use_container_width=True
    )

# ==========================================
# PREDICTION
# ==========================================

if submitted:

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }])

    processed_customer = preprocessor.transform(customer)

    probability = float(
        model.predict_proba(processed_customer)[0][1]
    )
    prediction = "Yes" if probability >= 0.40 else "No"
    

    # Risk categories
    if probability >= 0.60:
        risk_level = "HIGH RISK"
        risk_color = "#f87171"
        retention_action = (
            "Prioritize this customer for personalized retention offers, "
            "proactive support, and contract incentives."
        )

    elif probability >= 0.35:
        risk_level = "MEDIUM RISK"
        risk_color = "#fbbf24"
        retention_action = (
            "Monitor customer satisfaction, review service needs, "
            "and provide targeted engagement."
        )

    else:
        risk_level = "LOW RISK"
        risk_color = "#5eead4"
        retention_action = (
            "Maintain regular engagement, quality service, "
            "and customer loyalty programs."
        )

    # ==========================================
    # RESULTS DASHBOARD
    # ==========================================

    st.markdown("---")

    st.markdown("## 📈 Churn Prediction Results")

    res1, res2, res3 = st.columns(3)

    with res1:
        st.metric(
            label="Predicted Churn",
            value=str(prediction)
        )

    with res2:
        st.metric(
            label="Churn Probability",
            value=f"{probability * 100:.2f}%"
        )

    with res3:
        st.metric(
            label="Customer Tenure",
            value=f"{tenure} Months"
        )

    # Risk level card
    st.markdown(f"""
    <div style="
    background: #172438;
    border: 1px solid #263b53;
    border-radius: 15px;
    padding: 25px;
    margin-top: 20px;
    text-align: center;
    ">

    <p style="font-size: 15px; color: #94a3b8;">
    CUSTOMER RISK CLASSIFICATION
    </p>

    <h2 style="font-size: 30px; color: {risk_color} !important;">
    {risk_level}
    </h2>

    <p style="font-size: 16px;">
    Estimated churn probability: {probability * 100:.2f}%
    </p>

    </div>
    """, unsafe_allow_html=True)

    # Probability bar
    st.markdown("### Churn Probability Indicator")

    st.progress(probability)

    st.caption(
        "This bar represents the model's estimated churn probability."
    )

    # Retention recommendation
    st.markdown("### 🎯 Recommended Retention Strategy")

    st.markdown(f"""
    <div style="
    background: #172438;
    border-left: 5px solid {risk_color};
    border-radius: 12px;
    padding: 22px;
    margin-top: 10px;
    ">

    <h4 style="color: {risk_color} !important;">
    {risk_level}
    </h4>

    <p style="font-size: 16px;">
    {retention_action}
    </p>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.info(
        "This prediction is a machine learning estimate, "
        "not a guarantee of future customer behavior."
    )

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div style="text-align: center; padding: 10px;">

<p style="color: #64748b; font-size: 13px;">
CUSTOMER RETENTION AI • MACHINE LEARNING PROJECT
</p>

<p style="color: #64748b; font-size: 12px;">
Built with Python, Scikit-learn and Streamlit
</p>

</div>
""", unsafe_allow_html=True)
