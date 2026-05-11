import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# LOAD MODELS
# -----------------------------
log_model = joblib.load("logistic_model.pkl")
tree_model = joblib.load("decision_tree_model.pkl")
stats = joblib.load("stats.pkl")

mean_amount = stats["mean_amount"]
std_amount = stats["std_amount"]
features = stats["features"]

# -----------------------------
# PAGE CONFIG (IMPORTANT FOR UI)
# -----------------------------
st.set_page_config(
    page_title="Fraud Detection AI",
    page_icon="💳",
    layout="wide"
)

# -----------------------------
# HEADER UI
# -----------------------------
st.markdown("""
    <style>
    .main-title {
        font-size:40px;
        font-weight:bold;
        color:#1f77b4;
    }
    .sub-text {
        font-size:18px;
        color:gray;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">💳 AI Fraud Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Z-Score + Logistic Regression + Decision Tree Explainable AI</div>', unsafe_allow_html=True)

st.write("---")

# -----------------------------
# INPUT SECTION (CLEAN UI)
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    amount = st.number_input("💰 Transaction Amount", value=5000)
    time = st.slider("⏰ Transaction Hour", 0, 23, 12)

with col2:
    transactions_last_hour = st.number_input("🔁 Transactions (Last Hour)", value=1)
    is_international = st.selectbox("🌍 International Transaction", [0, 1])

st.write("---")

# -----------------------------
# BUTTON
# -----------------------------
if st.button("🔍 Analyze Transaction", use_container_width=True):

    # Z-score
    z = (amount - mean_amount) / std_amount
    outlier = 1 if abs(z) > 3 else 0

    input_data = pd.DataFrame([{
        "Amount": amount,
        "Time": time,
        "Transactions_Last_Hour": transactions_last_hour,
        "Is_International": is_international,
        "Outlier_Flag": outlier
    }])

    # Prediction
    prob = log_model.predict_proba(input_data[features])[:, 1][0]
    pred = log_model.predict(input_data[features])[0]

    # -----------------------------
    # RESULT CARDS UI
    # -----------------------------
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("📊 Fraud Probability", f"{prob:.2f}")

    with col2:
        st.metric("⚠️ Z-Score", f"{z:.2f}")

    with col3:
        status = "FRAUD 🚨" if pred == 1 else "NORMAL ✅"
        st.metric("🧾 Status", status)

    st.write("---")

    # -----------------------------
    # ALERT BOX
    # -----------------------------
    if pred == 1:
        st.error("🚨 High Risk Transaction Detected!")
    else:
        st.success("✅ Transaction Looks Safe")

    # -----------------------------
    # EXPLANATION PANEL
    # -----------------------------
    st.subheader("🧠 AI Explanation")

    reasons = []

    if amount > 25000:
        reasons.append("High transaction amount")
    if time in [1, 2, 3, 4]:
        reasons.append("Unusual transaction time")
    if transactions_last_hour > 5:
        reasons.append("Too many transactions in short time")
    if is_international == 1:
        reasons.append("International transaction")
    if outlier == 1:
        reasons.append("Statistical outlier detected (Z-Score)")

    if reasons:
        for r in reasons:
            st.write("🔹", r)
    else:
        st.write("No suspicious pattern detected")

    # -----------------------------
    # SIMPLE RISK BAR
    # -----------------------------
    st.write("---")
    st.subheader("📈 Risk Level")

    st.progress(min(int(prob * 100), 100))