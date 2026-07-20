# ==========================================================
# Credit Card Fraud Detection using CTGAN
# Streamlit Dashboard
# Part 1
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# Load Model
# ---------------------------------------------------------

@st.cache_resource
def load_model():

    model = joblib.load("models/random_forest_ctgan.pkl")
    scaler = joblib.load("models/standard_scaler.pkl")

    return model, scaler


model, scaler = load_model()

# ---------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------

st.markdown("""
<style>

.stApp{
    background:#0E1117;
}

h1,h2,h3{
    color:white;
}

[data-testid="stSidebar"]{
    background:#111827;
}

div.stButton > button{
    width:100%;
    height:55px;
    border-radius:10px;
    font-size:18px;
    font-weight:bold;
    background:#00B4D8;
    color:white;
}

div.stButton > button:hover{
    background:#0096C7;
    color:white;
}

.metric-box{

    background:#1F2937;

    padding:20px;

    border-radius:12px;

    text-align:center;

}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

st.sidebar.image(
    "https://img.icons8.com/color/96/bank-card-back-side.png",
    width=80
)

st.sidebar.title("Fraud Detection AI")

page = st.sidebar.radio(

    "Navigation",

    [

        "🏠 Home",

        "🔍 Predict",

        "📊 Performance",

        "ℹ️ About"

    ]

)

st.sidebar.markdown("---")

st.sidebar.success("Model : Random Forest")

st.sidebar.info("Dataset : Credit Card Fraud")

# ==========================================================
# HOME PAGE
# ==========================================================

if page == "🏠 Home":

    st.title("💳 Credit Card Fraud Detection using CTGAN")

    st.markdown("""
Detect fraudulent credit card transactions using a **Random Forest**
model trained on **CTGAN-generated synthetic data**.
""")

    st.markdown("---")

    # ==============================
    # Statistics
    # ==============================

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            label="Transactions",
            value="284,807"
        )

    with c2:
        st.metric(
            label="Fraud Cases",
            value="492"
        )

    with c3:
        st.metric(
            label="Models",
            value="4"
        )

    with c4:
        st.metric(
            label="Best Model",
            value="Random Forest"
        )

    st.markdown("---")

    # ==============================
    # Workflow
    # ==============================

    st.header("📌 Project Workflow")

    workflow_path = "graphs/workflow.png"

    if os.path.exists(workflow_path):

        st.image(
            workflow_path,
            caption="Complete Credit Card Fraud Detection Workflow",
            use_container_width=True
        )

    else:

        st.warning("Workflow image not found.")

    st.markdown("---")

    # ==============================
    # Features
    # ==============================

    st.header("🚀 Project Features")

    col1, col2 = st.columns(2)

    with col1:

        st.success("✅ Credit Card Fraud Detection")

        st.success("✅ CTGAN Synthetic Data Generation")

        st.success("✅ Data Preprocessing")

        st.success("✅ Exploratory Data Analysis")

        st.success("✅ Feature Scaling")

    with col2:

        st.success("✅ Random Forest Classifier")

        st.success("✅ XGBoost Comparison")

        st.success("✅ Model Performance Dashboard")

        st.success("✅ Real-Time Prediction")

        st.success("✅ Streamlit Deployment")

    st.markdown("---")

    # ==============================
    # Technology Stack
    # ==============================

    st.header("🛠 Technology Stack")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:

        st.info("""
Python

Pandas

NumPy

Scikit-Learn
""")

    with tech2:

        st.info("""
CTGAN

Joblib

Matplotlib

Google Colab
""")

    with tech3:

        st.info("""
VS Code

GitHub

Streamlit

Machine Learning
""")

    st.markdown("---")

    # ==============================
    # Best Model
    # ==============================

    st.header("🏆 Best Performing Model")

    st.success("""
**Random Forest**

Accuracy : 99.98%

Precision : 97.90%

Recall : 86.70%

ROC-AUC : 99.95%
""")

    st.markdown("---")

    # ==============================
    # Footer
    # ==============================

    st.caption(
        "AI/ML Internship Project • Credit Card Fraud Detection using CTGAN • Developed using Python & Streamlit"
    )

# PREDICT PAGE

elif page == "🔍 Predict":

    st.title("🔍 Credit Card Fraud Prediction")

    st.write("Enter the transaction details below.")

    st.markdown("---")

    # Basic Inputs
    col1, col2 = st.columns(2)

    with col1:
        time = st.number_input(
            "Time",
            value=0.0,
            format="%.6f"
        )

    with col2:
        amount = st.number_input(
            "Amount",
            value=0.0,
            format="%.2f"
        )

    st.markdown("### PCA Features")

    features = []

    cols = st.columns(4)

    for i in range(1, 29):

        with cols[(i-1) % 4]:

            value = st.number_input(
                f"V{i}",
                value=0.0,
                format="%.6f",
                key=f"v{i}"
            )

            features.append(value)

    st.markdown("---")


    # Predict Button
    

    if st.button("🚀 Predict Transaction"):

        try:

            input_data = [[
                time,
                *features,
                amount
            ]]

            columns = [
                "Time",
                "V1","V2","V3","V4","V5","V6","V7","V8",
                "V9","V10","V11","V12","V13","V14","V15",
                "V16","V17","V18","V19","V20","V21","V22",
                "V23","V24","V25","V26","V27","V28",
                "Amount"
            ]

            input_df = pd.DataFrame(
                input_data,
                columns=columns
            )

            scaled = scaler.transform(input_df)

            prediction = model.predict(scaled)

            probabilities = model.predict_proba(scaled)

            genuine_prob = probabilities[0][0] * 100
            fraud_prob = probabilities[0][1] * 100

            st.markdown("---")

            if prediction[0] == 0:

                st.success("✅ Genuine Transaction")

            else:

                st.error("🚨 Fraudulent Transaction")

            st.subheader("Prediction Probability")

            c1, c2 = st.columns(2)

            with c1:
                st.metric(
                    "✅ Genuine",
                    f"{genuine_prob:.2f}%"
                )

            with c2:
                st.metric(
                    "🚨 Fraud",
                    f"{fraud_prob:.2f}%"
                )

            st.progress(
                float(max(genuine_prob, fraud_prob))/100
            )

            st.markdown("---")

            st.subheader("Transaction Summary")

            st.dataframe(
                input_df,
                use_container_width=True
            )

            with st.expander("Raw Model Output"):

                st.write("Prediction :", prediction)

                st.write("Probabilities :")

                st.write(probabilities)

        except Exception as e:

            st.error(f"Prediction Error : {e}")


# PERFORMANCE PAGE

elif page == "📊 Performance":

    st.title("📊 Model Performance Dashboard")

    st.write(
        """
        This page shows the performance of the trained
        Random Forest model using CTGAN-generated synthetic data.
        """
    )

    st.markdown("---")

    # --------------------------------------------------
    # Performance Metrics
    # --------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", "99.98%")
    c2.metric("Precision", "97.90%")
    c3.metric("Recall", "86.70%")
    c4.metric("ROC-AUC", "99.95%")

    st.markdown("---")

    # --------------------------------------------------
    # Model Comparison
    # --------------------------------------------------

    st.header("📈 Model Comparison")

    graph_path = "graphs/comparison_accuracy.png"

    if os.path.exists(graph_path):
        st.image(graph_path, use_container_width=True)
    else:
        st.warning("comparison_accuracy.png not found.")

    graph_path = "graphs/comparison_roc-auc.png"

    if os.path.exists(graph_path):
        st.image(graph_path, use_container_width=True)
    else:
        st.warning("comparison_roc-auc.png not found.")

    st.markdown("---")

    # --------------------------------------------------
    # ROC Curve
    # --------------------------------------------------

    st.header("📉 ROC Curve")

    graph_path = "graphs/roc_curve_comparison.png"

    if os.path.exists(graph_path):
        st.image(graph_path, use_container_width=True)
    else:
        st.warning("roc_curve_comparison.png not found.")

    st.markdown("---")

    # --------------------------------------------------
    # Precision Recall Curve
    # --------------------------------------------------

    st.header("📊 Precision Recall Curve")

    graph_path = "graphs/precision_recall_curve_comparison.png"

    if os.path.exists(graph_path):
        st.image(graph_path, use_container_width=True)
    else:
        st.warning("precision_recall_curve_comparison.png not found.")

    st.markdown("---")

    # --------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------

    st.header("🧮 Confusion Matrix")

    graph_path = "graphs/confusion_matrix_best_model_ctgan.png"

    if os.path.exists(graph_path):
        st.image(graph_path, use_container_width=True)
    else:
        st.warning("confusion_matrix_best_model_ctgan.png not found.")

    st.markdown("---")

    # --------------------------------------------------
    # Feature Importance
    # --------------------------------------------------

    st.header("🌳 Feature Importance")

    graph_path = "graphs/feature_importance_random_forest.png"

    if os.path.exists(graph_path):
        st.image(graph_path, use_container_width=True)
    else:
        st.warning("feature_importance_random_forest.png not found.")

    st.markdown("---")

    # --------------------------------------------------
    # CTGAN Visualization
    # --------------------------------------------------

    st.header("🤖 CTGAN Real vs Synthetic")

    graph_path = "graphs/ctgan_real_vs_synthetic_pca.png"

    if os.path.exists(graph_path):
        st.image(graph_path, use_container_width=True)
    else:
        st.warning("ctgan_real_vs_synthetic_pca.png not found.")

    st.markdown("---")

    st.success("✔ Model evaluation completed successfully.")

# ==========================================================
# ABOUT PAGE
# ==========================================================

elif page == "ℹ️ About":

    st.title("ℹ️ About This Project")

    st.markdown("---")

    st.header("📌 Project Title")

    st.info("""
    Enhancing Credit Card Fraud Detection Using
    Synthetic Transactions Generated by CTGAN
    """)

    st.markdown("---")

    st.header("🎯 Project Objective")

    st.write("""
The objective of this project is to improve credit card fraud
detection by generating realistic synthetic fraud transactions
using CTGAN (Conditional Tabular GAN).

The generated transactions help solve the class imbalance problem
and improve the performance of machine learning models.
""")

    st.markdown("---")

    st.header("📂 Dataset")

    st.write("""
Dataset Used:

• Credit Card Fraud Detection Dataset

Total Transactions : 284,807

Fraud Transactions : 492

Features : 30

Target Variable : Class
""")

    st.markdown("---")

    st.header("🤖 Machine Learning Workflow")

    workflow = [

        "Load Dataset",

        "Data Cleaning",

        "Exploratory Data Analysis",

        "Train-Test Split",

        "Generate Fraud Samples using CTGAN",

        "Combine Real + Synthetic Data",

        "Feature Scaling",

        "Train Machine Learning Models",

        "Evaluate Performance",

        "Deploy using Streamlit"

    ]

    for step in workflow:

        st.success(step)

    st.markdown("---")

    st.header("🧠 Machine Learning Models")

    models = pd.DataFrame({

        "Model":[

            "Logistic Regression",

            "Decision Tree",

            "Random Forest",

            "XGBoost"

        ],

        "Purpose":[

            "Baseline",

            "Classification",

            "Best Performing",

            "Performance Comparison"

        ]

    })

    st.dataframe(models, use_container_width=True)

    st.markdown("---")

    st.header("🛠 Technologies Used")

    tech1, tech2 = st.columns(2)

    with tech1:

        st.success("Python")

        st.success("Pandas")

        st.success("NumPy")

        st.success("Scikit-Learn")

        st.success("Matplotlib")

    with tech2:

        st.success("CTGAN")

        st.success("Streamlit")

        st.success("Joblib")

        st.success("VS Code")

        st.success("Google Colab")

    st.markdown("---")

    st.header("📈 Project Highlights")

    st.write("""
✅ Solves the class imbalance problem using CTGAN.

✅ Trained multiple machine learning algorithms.

✅ Random Forest selected as the best-performing model.

✅ Interactive Streamlit dashboard for real-time prediction.

✅ Professional deployment-ready AI/ML project.
""")

    st.markdown("---")

    st.header("👨‍💻 Developer")

    st.write("""
**Name:** Mohit Raj

**Project:** AI/ML Internship Project

**University:** University of Engineering & Management (UEM), Jaipur

**Technology Stack:** Python • Machine Learning • CTGAN • Streamlit
""")

    st.markdown("---")

    st.success("🎉 Thank you for exploring this Credit Card Fraud Detection project!")