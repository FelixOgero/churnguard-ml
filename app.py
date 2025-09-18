import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("Telco-Customer-Churn.csv")
    df = df.dropna()
    return df

df = load_data()

# -----------------------------
# Layout
# -----------------------------
st.set_page_config(page_title="ChurnGuard", layout="wide")
st.title("🚨 ChurnGuard: Customer Churn Prediction Dashboard")

st.sidebar.header("Options")
show_data = st.sidebar.checkbox("Show Raw Data")

# -----------------------------
# EDA
# -----------------------------
st.subheader("Exploratory Data Analysis (EDA)")

col1, col2 = st.columns(2)

with col1:
    st.write("Churn Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x="Churn", data=df, ax=ax)
    st.pyplot(fig)

with col2:
    st.write("Monthly Charges by Churn")
    fig, ax = plt.subplots()
    sns.boxplot(x="Churn", y="MonthlyCharges", data=df, ax=ax)
    st.pyplot(fig)

if show_data:
    st.subheader("Raw Data Sample")
    st.dataframe(df.head(20))

# -----------------------------
# Preprocessing
# -----------------------------
st.subheader("⚙️ Data Preprocessing")

X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].apply(lambda x: 1 if x == "Yes" else 0)

# Encode categorical features
X = pd.get_dummies(X, drop_first=True)

# Scale numerical features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# Models
# -----------------------------
st.subheader("🔮 Train Models")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    results.append([name, acc, prec, rec, f1])

results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score"])
st.dataframe(results_df)

# -----------------------------
# Confusion Matrix
# -----------------------------
st.subheader("📊 Confusion Matrix (Selected Model)")

chosen_model = st.selectbox("Select Model for Analysis", list(models.keys()))
model = models[chosen_model]
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"], ax=ax)
st.pyplot(fig)

# -----------------------------
# User Prediction
# -----------------------------
st.subheader("🧑‍💻 Predict Customer Churn")

def user_input():
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    monthly_charges = st.slider("Monthly Charges", 10, 120, 50)
    total_charges = tenure * monthly_charges
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])

    data = {
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Contract": contract,
        "InternetService": internet,
        "PaymentMethod": payment,
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents
    }
    return pd.DataFrame([data])

input_df = user_input()

# Encode input same as training
full_df = pd.concat([df.drop(columns=["customerID", "Churn"]), input_df], axis=0)
full_encoded = pd.get_dummies(full_df, drop_first=True)

# Take the last row (the input) and align with training columns
input_processed = full_encoded.tail(1)
input_processed = input_processed.reindex(columns=X.columns, fill_value=0)

# Scale with the fitted scaler
input_scaled = scaler.transform(input_processed)

# Prediction
prediction = model.predict(input_scaled)[0]
prob = model.predict_proba(input_scaled)[0][1]

if prediction == 1:
    st.error(f"⚠️ This customer is at HIGH risk of churn (probability: {prob:.2f})")
else:
    st.success(f"✅ This customer is NOT likely to churn (probability: {prob:.2f})")
