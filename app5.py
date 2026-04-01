import streamlit as st
import numpy as np
import pickle
import sqlite3
import pandas as pd
import hashlib
import matplotlib.pyplot as plt

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="Diabetes Prediction App", layout="wide")

# -------------------- MODEL LOAD --------------------
model = pickle.load(open("model.pkl", "rb"))

# -------------------- DATABASE --------------------
conn = sqlite3.connect("diabetes.db", check_same_thread=False)
c = conn.cursor()

# Tables
c.execute('''CREATE TABLE IF NOT EXISTS users (username TEXT, password TEXT)''')
c.execute('''CREATE TABLE IF NOT EXISTS patients (
    pregnancies INTEGER, glucose INTEGER, bp INTEGER, skin INTEGER,
    insulin INTEGER, bmi REAL, dpf REAL, age INTEGER, result INTEGER)''')
conn.commit()

# -------------------- SECURITY --------------------
def make_hash(password):
    return hashlib.sha256(password.encode()).hexdigest()

def login_user(username, password):
    c.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
    return c.fetchall()

def add_user(username, password):
    c.execute("INSERT INTO users VALUES (?,?)", (username, password))
    conn.commit()

# -------------------- SESSION --------------------
if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False

# -------------------- SIDEBAR --------------------
st.sidebar.title("💉 Diabetes App")
menu = ["Login", "Signup", "Dashboard"]
choice = st.sidebar.radio("Navigation", menu)

# -------------------- LOGIN --------------------
if choice == "Login" and not st.session_state['logged_in']:
    st.title("🔐 Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type='password')

    if st.button("Login"):
        if login_user(username, make_hash(password)):
            st.session_state['logged_in'] = True
            st.success("Login Successful ✅")
        else:
            st.error("Invalid Credentials ❌")

# -------------------- SIGNUP --------------------
elif choice == "Signup":
    st.title("📝 Create Account")

    new_user = st.text_input("Username")
    new_pass = st.text_input("Password", type='password')

    if st.button("Signup"):
        add_user(new_user, make_hash(new_pass))
        st.success("Account Created ✅")

# -------------------- DASHBOARD --------------------
elif st.session_state['logged_in']:

    st.title("📊 Diabetes Prediction Dashboard")

    if st.sidebar.button("Logout"):
        st.session_state['logged_in'] = False

    # ---------- INPUT ----------
    st.subheader("Enter Patient Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0)
        glucose = st.number_input("Glucose", min_value=0)

    with col2:
        bp = st.number_input("Blood Pressure", min_value=0)
        skin = st.number_input("Skin Thickness", min_value=0)

    with col3:
        insulin = st.number_input("Insulin", min_value=0)
        bmi = st.number_input("BMI", min_value=0.0)
        dpf = st.number_input("DPF", min_value=0.0)
        age = st.number_input("Age", min_value=1)

    # ---------- PREDICT ----------
    if st.button("🚀 Predict"):
        input_data = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])
        result = model.predict(input_data)
        prob = model.predict_proba(input_data)

        # Save
        c.execute("INSERT INTO patients VALUES (?,?,?,?,?,?,?,?,?)",
                  (pregnancies, glucose, bp, skin, insulin, bmi, dpf, age, int(result[0])))
        conn.commit()

        # ---------- RESULT ----------
        st.subheader("🧾 Prediction Result")

        if result[0] == 1:
            st.error("⚠️ Patient has HIGH chances of Diabetes")
            st.write("👉 Please consult a doctor")
            confidence = prob[0][1]
        else:
            st.success("✅ Patient has LOW chances of Diabetes")
            st.write("👉 Maintain healthy lifestyle")
            confidence = prob[0][0]

        st.info(f"Model Confidence: {round(confidence*100, 2)}%")

    # ---------- DATA ----------
    st.subheader("📋 Patient Data")

    data = c.execute("SELECT * FROM patients").fetchall()
    df = pd.DataFrame(data, columns=["Preg", "Glucose", "BP", "Skin", "Insulin", "BMI", "DPF", "Age", "Result"])
    st.dataframe(df)

    # ---------- GRAPH ----------
    st.subheader("📈 Visualization")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Age Distribution")
        fig1, ax1 = plt.subplots()
        ax1.hist(df["Age"])
        st.pyplot(fig1)

    with col2:
        st.write("Glucose Distribution")
        fig2, ax2 = plt.subplots()
        ax2.hist(df["Glucose"])
        st.pyplot(fig2)

    # ---------- DOWNLOAD ----------
    st.subheader("📥 Export Data")
    csv = df.to_csv(index=False)
    st.download_button("Download CSV", csv, "patients.csv")

    # ---------- CLEAR ----------
    if st.button("🗑️ Clear All Data"):
        c.execute("DELETE FROM patients")
        conn.commit()
        st.warning("All Data Cleared")