"""
Loan Approval Predictor — Streamlit app.

Loads the pre-trained Random Forest model (see train_model.py) and presents:
  1. Project overview
  2. Data exploration (EDA)
  3. Model performance & feature importance
  4. A live prediction form

Run locally with: streamlit run app.py
"""
import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "model_artifacts")


# ---------- Cached loaders ----------

@st.cache_resource
def load_model():
    return joblib.load(os.path.join(ARTIFACT_DIR, "loan_model.joblib"))


@st.cache_data
def load_artifacts():
    with open(os.path.join(ARTIFACT_DIR, "feature_columns.json")) as f:
        feature_columns = json.load(f)
    with open(os.path.join(ARTIFACT_DIR, "metrics.json")) as f:
        metrics = json.load(f)
    with open(os.path.join(ARTIFACT_DIR, "education_order.json")) as f:
        education_order = json.load(f)
    feature_importance_df = pd.read_csv(
        os.path.join(ARTIFACT_DIR, "feature_importance.csv")
    )
    return feature_columns, metrics, education_order, feature_importance_df


@st.cache_data
def load_clean_data():
    df = pd.read_csv(os.path.join(BASE_DIR, "loan_approval_dataset.csv"))
    df.columns = df.columns.str.strip()
    text_cols = df.select_dtypes(include="object").columns
    for col in text_cols:
        df[col] = df[col].str.strip()
    df = df.drop_duplicates().reset_index(drop=True)

    for col in ["income_annum", "loan_amount"]:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        upper_limit = Q3 + 1.5 * IQR
        df[col] = df[col].clip(upper=upper_limit)

    df["Total_Assets"] = (
        df["residential_assets_value"] + df["commercial_assets_value"]
        + df["luxury_assets_value"] + df["bank_asset_value"]
    )
    df["Loan_to_Income_Ratio"] = df["loan_amount"] / (df["income_annum"] + 1)
    df["Asset_to_Loan_Ratio"] = df["Total_Assets"] / (df["loan_amount"] + 1)
    df["High_Dependents"] = (df["no_of_dependents"] > 2).astype(int)
    return df


model = load_model()
feature_columns, metrics, education_order, feature_importance_df = load_artifacts()
df = load_clean_data()

# ---------- Sidebar ----------

with st.sidebar:
    st.markdown("## 🏦 Loan Approval Predictor")
    st.caption("Random Forest classifier trained on 4,270 loan applications")
    page = st.radio(
        "Navigate",
        ["Overview", "Explore the Data", "Model Performance", "Try a Prediction"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Built by** Divyanshi Bajpai")
    st.caption("Random Forest · scikit-learn · Streamlit")

# ---------- Page: Overview ----------

if page == "Overview":
    st.title("🏦 Loan Approval Predictor")
    st.markdown(
        "A machine learning pipeline that predicts whether a bank loan "
        "application will be **Approved** or **Rejected**, based on applicant "
        "financial and demographic details."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Applications", f"{df.shape[0]:,}")
    c2.metric("Features used", len(feature_columns))
    c3.metric("Test Accuracy", f"{metrics['tuned']['accuracy']*100:.1f}%")
    c4.metric("Test F1 Score", f"{metrics['tuned']['f1']:.3f}")

    st.divider()
    st.subheader("Pipeline")
    st.markdown(
        """
        1. **Load & clean** the raw CSV — strip whitespace, drop duplicates
        2. **Explore** the data — distributions, boxplots, correlations
        3. **Engineer features** — cap outliers (IQR), build ratio features
        4. **Encode** categorical columns (education, self-employed, target)
        5. **Split** into train/test sets (80/20, stratified)
        6. **Train** a Random Forest classifier
        7. **Tune** hyperparameters with 5-fold cross-validated GridSearchCV
        8. **Evaluate** with accuracy, precision, recall, F1, confusion matrix
        9. **Deploy** as this interactive app
        """
    )

    st.subheader("Tech stack")
    st.markdown(
        "`Python` · `pandas` · `NumPy` · `scikit-learn` (Random Forest, "
        "GridSearchCV) · `matplotlib` · `Streamlit`"
    )

# ---------- Page: Explore the Data ----------

elif page == "Explore the Data":
    st.title("📊 Explore the Data")

    st.subheader("Target distribution")
    status_counts = df["loan_status"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(status_counts.index, status_counts.values, color=["#2a9d8f", "#e76f51"])
    ax.set_ylabel("Count")
    st.pyplot(fig)
    st.caption(
        f"{status_counts.get('Approved', 0)} Approved / "
        f"{status_counts.get('Rejected', 0)} Rejected "
        f"({df['loan_status'].value_counts(normalize=True).get('Approved', 0)*100:.1f}% approval rate)"
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("CIBIL score distribution")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(df["cibil_score"], bins=30, edgecolor="black", color="#457b9d")
        ax.set_xlabel("CIBIL Score")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)
    with col2:
        st.subheader("Annual income distribution")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(df["income_annum"], bins=30, edgecolor="black", color="#e9c46a")
        ax.set_xlabel("Income (Annum)")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)

    st.subheader("Loan status by education level")
    fig, ax = plt.subplots(figsize=(6, 4))
    df.groupby("education")["loan_status"].value_counts().unstack().plot(
        kind="bar", ax=ax, color=["#e76f51", "#2a9d8f"]
    )
    ax.set_ylabel("Count")
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Correlation heatmap")
    numeric_df = df.copy()
    numeric_df["_status_temp"] = df["loan_status"].map({"Approved": 1, "Rejected": 0})
    corr = numeric_df.select_dtypes(include="number").corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    st.pyplot(fig)

    with st.expander("See raw sample rows"):
        st.dataframe(df.head(20))

# ---------- Page: Model Performance ----------

elif page == "Model Performance":
    st.title("📈 Model Performance")

    tuned = metrics["tuned"]
    baseline = metrics["baseline"]

    st.subheader("Tuned model vs. baseline")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{tuned['accuracy']*100:.2f}%",
              f"{(tuned['accuracy']-baseline['accuracy'])*100:+.2f} pts vs baseline")
    c2.metric("Precision", f"{tuned['precision']*100:.2f}%",
              f"{(tuned['precision']-baseline['precision'])*100:+.2f} pts")
    c3.metric("Recall", f"{tuned['recall']*100:.2f}%",
              f"{(tuned['recall']-baseline['recall'])*100:+.2f} pts")
    c4.metric("F1 Score", f"{tuned['f1']:.4f}",
              f"{(tuned['f1']-baseline['f1']):+.4f}")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Best hyperparameters (GridSearchCV, 5-fold CV)")
        st.json(metrics["best_params"])
        st.caption(f"Best cross-validated F1: {metrics['best_cv_f1']:.4f}")

        st.subheader("Confusion matrix")
        cm = np.array(metrics["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(cm, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max()/2 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Rejected", "Approved"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Rejected", "Approved"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        st.pyplot(fig)

    with col2:
        st.subheader("Feature importance")
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.barh(feature_importance_df["Feature"], feature_importance_df["Importance"],
                color="#2a9d8f")
        ax.invert_yaxis()
        ax.set_xlabel("Importance")
        plt.tight_layout()
        st.pyplot(fig)

    st.subheader("Full classification report")
    report_df = pd.DataFrame(metrics["classification_report"]).T
    st.dataframe(report_df.style.format("{:.3f}"))

# ---------- Page: Try a Prediction ----------

elif page == "Try a Prediction":
    st.title("🔮 Try a Prediction")
    st.markdown("Enter applicant details to get a live loan approval prediction.")

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            no_of_dependents = st.number_input("Number of Dependents", 0, 10, 0)
            education = st.selectbox("Education", list(education_order.keys()))
            self_employed = st.selectbox("Self Employed", ["No", "Yes"])
            income_annum = st.number_input("Annual Income (₹)", 0, 20_000_000, 5_000_000, step=100_000)
            cibil_score = st.slider("CIBIL Score", 300, 900, 650)
            loan_amount = st.number_input("Loan Amount Requested (₹)", 0, 50_000_000, 10_000_000, step=100_000)
            loan_term = st.number_input("Loan Term (years)", 1, 30, 10)
        with c2:
            residential_assets_value = st.number_input("Residential Assets Value (₹)", 0, 50_000_000, 2_000_000, step=100_000)
            commercial_assets_value = st.number_input("Commercial Assets Value (₹)", 0, 50_000_000, 2_000_000, step=100_000)
            luxury_assets_value = st.number_input("Luxury Assets Value (₹)", 0, 50_000_000, 5_000_000, step=100_000)
            bank_asset_value = st.number_input("Bank Asset Value (₹)", 0, 50_000_000, 2_000_000, step=100_000)

        submitted = st.form_submit_button("Predict", use_container_width=True)

    if submitted:
        total_assets = (residential_assets_value + commercial_assets_value
                         + luxury_assets_value + bank_asset_value)
        loan_to_income_ratio = loan_amount / (income_annum + 1)
        asset_to_loan_ratio = total_assets / (loan_amount + 1)
        high_dependents = 1 if no_of_dependents > 2 else 0

        input_data = pd.DataFrame([{
            "no_of_dependents": no_of_dependents,
            "education": education_order[education],
            "self_employed": 1 if self_employed == "Yes" else 0,
            "income_annum": income_annum,
            "loan_amount": loan_amount,
            "loan_term": loan_term,
            "cibil_score": cibil_score,
            "residential_assets_value": residential_assets_value,
            "commercial_assets_value": commercial_assets_value,
            "luxury_assets_value": luxury_assets_value,
            "bank_asset_value": bank_asset_value,
            "Total_Assets": total_assets,
            "Loan_to_Income_Ratio": loan_to_income_ratio,
            "Asset_to_Loan_Ratio": asset_to_loan_ratio,
            "High_Dependents": high_dependents,
        }])[feature_columns]

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]

        if prediction == 1:
            st.success(f"### ✅ APPROVED  \nConfidence: {probability[1]*100:.1f}%")
        else:
            st.error(f"### ❌ REJECTED  \nConfidence: {probability[0]*100:.1f}%")

        st.progress(float(probability[1]), text=f"Approval probability: {probability[1]*100:.1f}%")
