# 🏦 Loan Approval Predictor

A machine learning pipeline that predicts whether a bank loan application will be **Approved** or **Rejected**, based on applicant financial and demographic details. Built end-to-end: data cleaning, EDA, feature engineering, model training, hyperparameter tuning, evaluation, and a deployed Streamlit app.

**Live Demo:** _add your Streamlit Community Cloud link here after deploying_

---

## 📊 Dataset

[Loan Approval Prediction dataset](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset) — 4,269 loan applications with 13 columns: applicant demographics (dependents, education, self-employment), financials (income, CIBIL score), loan details (amount, term), asset values (residential, commercial, luxury, bank), and the target label `loan_status`.

## 🛠️ Pipeline

1. **Load & clean** — strip whitespace from column names/values, drop duplicates
2. **Exploratory Data Analysis** — distributions, boxplots, correlation heatmap
3. **Feature engineering** — IQR outlier capping on income/loan amount; new features: `Total_Assets`, `Loan_to_Income_Ratio`, `Asset_to_Loan_Ratio`, `High_Dependents`
4. **Encoding** — label encoding for education, self-employed, and the target
5. **Train/test split** — 80/20, stratified on the target
6. **Model** — Random Forest Classifier (scikit-learn)
7. **Hyperparameter tuning** — 5-fold cross-validated `GridSearchCV` over `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`
8. **Evaluation** — accuracy, precision, recall, F1, confusion matrix, classification report
9. **Feature importance** — ranks which factors drive approval decisions
10. **Deployment** — interactive Streamlit app for live predictions

## 📈 Results

- **Test accuracy:** ~99.9%
- **Test F1 score:** ~0.999
- **Top predictor:** `cibil_score` (~76% of feature importance) — consistent with how real lenders weight credit history

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Data / ML | Python, pandas, NumPy, scikit-learn |
| Visualization | matplotlib |
| App / Deployment | Streamlit, Streamlit Community Cloud |

## 🚀 Run Locally

```bash
git clone https://github.com/DivyanshiBajpai2007/loan-approval-project
cd loan-approval-project
pip install -r requirements.txt

# (optional) retrain the model — a pre-trained one is already included
python train_model.py

# launch the app
streamlit run app.py
```

## 📁 Project Structure

```
loan_approval_project/
├── app.py                  # Streamlit app (EDA, model performance, live predictions)
├── train_model.py          # Full training pipeline; saves artifacts to model_artifacts/
├── main.py                 # Original script version (console-based)
├── model_artifacts/        # Saved model, metrics, feature importances
├── loan_approval_dataset.csv
├── requirements.txt
└── README.md
```

## 👩‍💻 About

**Divyanshi Bajpai**
3rd Year CSE-AI Student | Maharana Pratap Group of Institutions, Kanpur
