import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ======================
# CONFIG
# ======================
st.set_page_config(page_title="AI Intelligent Learning Platform", layout="wide")

# ======================
# LOGIN SYSTEM
# ======================
if "login" not in st.session_state:
    st.session_state.login = False

if not st.session_state.login:
    st.title("Secure Login")

    user = st.text_input("Username")
    pwd = st.text_input("Password", type="password")

    if st.button("Login"):
        if user == "admin" and pwd == "1234":
            st.session_state.login = True
            st.success("Login Successful")
            st.rerun()
        else:
            st.error("Invalid Credentials")
    st.stop()

# ======================
# MAIN TITLE
# ======================
st.title("Adaptive AI Intelligence System")

menu = st.sidebar.selectbox(
    "Navigation",
    ["Dashboard", "Train Model", "Prediction API", "Adaptive Tutor"]
)

# ======================
# DASHBOARD
# ======================
if menu == "Dashboard":

    st.header("Analytics Dashboard")

    file = st.file_uploader("Upload Dataset", type=["csv"])

    if file:
        df = pd.read_csv(file)
        st.dataframe(df.head())

        st.subheader("Dataset Info")
        st.write(df.describe())

        fig, ax = plt.subplots(figsize=(10,6))
        sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", ax=ax)
        st.pyplot(fig)

# ======================
# MODEL TRAINING
# ======================
if menu == "Train Model":

    st.header("Train ML Model")

    file = st.file_uploader("Upload Training Dataset", type=["csv"])

    if file:
        df = pd.read_csv(file)

        num = df.select_dtypes(include=np.number).columns
        df[num] = df[num].fillna(df[num].median())

        cat = df.select_dtypes(include="object").columns
        df[cat] = df[cat].fillna("Unknown")

        le = LabelEncoder()
        for col in cat:
            df[col] = le.fit_transform(df[col])

        target = st.selectbox("Select Target Column", df.columns)

        X = df.drop(columns=[target])
        y = df[target]

        if st.button("Train Model"):

            X_train,X_test,y_train,y_test = train_test_split(
                X,y,test_size=0.2,random_state=42
            )

            model = RandomForestClassifier()
            model.fit(X_train,y_train)

            pred = model.predict(X_test)

            acc = accuracy_score(y_test,pred)

            st.success(f"Model Accuracy: {round(acc*100,2)}%")

            st.session_state.model = model
            st.session_state.columns = X.columns

            # importance
            imp = pd.Series(model.feature_importances_, index=X.columns)
            top = imp.sort_values(ascending=False).head(10)

            fig, ax = plt.subplots()
            top.sort_values().plot(kind="barh", ax=ax)
            st.pyplot(fig)

# ======================
# PREDICTION API
# ======================
if menu == "Prediction API":

    st.header("Live Prediction Engine")

    if "model" not in st.session_state:
        st.warning("Train model first")
        st.stop()

    inputs = {}

    for col in st.session_state.columns:
        inputs[col] = st.number_input(col, value=0.0)

    if st.button("Predict"):

        arr = np.array(list(inputs.values())).reshape(1,-1)
        pred = st.session_state.model.predict(arr)

        st.success(f"Prediction Result: {pred[0]}")

# ======================
# ADAPTIVE AI TUTOR
# ======================
if menu == "Adaptive Tutor":

    st.header("Adaptive Learning Tutor")

    if "level" not in st.session_state:
        st.session_state.level = 1
        st.session_state.score = 0

    questions = {
        1: ("5 + 3 =", "8"),
        2: ("12 × 4 =", "48"),
        3: ("Solve: 2x + 6 = 14", "4")
    }

    q, ans = questions[st.session_state.level]

    st.write("Difficulty Level:", st.session_state.level)
    user_ans = st.text_input("Question: " + q)

    if st.button("Submit Answer"):

        if user_ans.strip() == ans:
            st.success("Correct!")
            st.session_state.score += 1
            st.session_state.level = min(3, st.session_state.level+1)

        else:
            st.error("Wrong")
            st.session_state.level = max(1, st.session_state.level-1)

    st.write("Score:", st.session_state.score)

# ======================
# REAL TIME LEARNING UPDATE
# ======================
st.sidebar.markdown("---")
st.sidebar.subheader("System Intelligence")

if st.sidebar.button("Simulate Learning Update"):
    st.sidebar.success("Model Updated with New Data")

st.sidebar.info("System adapts based on user performance")
