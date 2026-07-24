import matplotlib
matplotlib.use('Agg')  # non-interactive backend: saves plots to file without opening
                        # windows, avoiding the tkinter cleanup errors on script exit
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ---------- Task 1: Load Dataset ----------

df = pd.read_csv("loan_approval_dataset.csv")

# Fix column names: strip leading/trailing spaces (e.g. ' loan_status' -> 'loan_status')
df.columns = df.columns.str.strip()

# Strip whitespace from text column VALUES too (e.g. ' Approved' -> 'Approved')
text_cols = df.select_dtypes(include='str').columns
for col in text_cols:
    df[col] = df[col].str.strip()

print(df.head(10))
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.info())
print(df.describe())

print("\nLoan Status distribution:")
print(df['loan_status'].value_counts())
print(df['loan_status'].value_counts(normalize=True))


# ---------- Task 2: Exploratory Data Analysis ----------

print("\nMissing values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())

# Histogram of key numeric columns
plt.figure(figsize=(8, 5))
plt.hist(df['income_annum'], bins=30, edgecolor='black')
plt.title('Distribution of Annual Income')
plt.xlabel('Income (Annum)')
plt.ylabel('Frequency')
plt.savefig('income_histogram.png')
plt.close()

plt.figure(figsize=(8, 5))
plt.hist(df['cibil_score'], bins=30, edgecolor='black')
plt.title('Distribution of CIBIL Score')
plt.xlabel('CIBIL Score')
plt.ylabel('Frequency')
plt.savefig('cibil_score_histogram.png')
plt.close()

# Boxplots on numeric columns most likely to have outliers
numeric_check_cols = ['income_annum', 'loan_amount', 'loan_term', 'cibil_score']
for col in numeric_check_cols:
    plt.figure(figsize=(6, 4))
    plt.boxplot(df[col])
    plt.title(f'Boxplot of {col}')
    plt.savefig(f'boxplot_{col}.png')
    plt.close()

# Bar chart: loan status by education level (quick categorical relationship check)
plt.figure(figsize=(6, 5))
df.groupby('education')['loan_status'].value_counts().unstack().plot(kind='bar', ax=plt.gca())
plt.title('Loan Status by Education Level')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('status_by_education.png')
plt.close()

# Correlation heatmap (numeric columns only) — need loan_status as 0/1 temporarily to include it
df['_status_temp'] = df['loan_status'].map({'Approved': 1, 'Rejected': 0})
numeric_df = df.select_dtypes(include='number')
corr = numeric_df.corr()

plt.figure(figsize=(8, 7))
plt.imshow(corr, cmap='coolwarm', interpolation='none')
plt.colorbar()
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha='right')
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.close()

print(corr['_status_temp'].sort_values(ascending=False))
df = df.drop(columns=['_status_temp'])


# ---------- Task 3: Feature Engineering + Cleaning ----------

# Drop duplicates
df = df.drop_duplicates()
df = df.reset_index(drop=True)

# Cap outliers on income and loan amount using IQR method
for col in ['income_annum', 'loan_amount']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    upper_limit = Q3 + 1.5 * IQR
    df[col] = df[col].clip(upper=upper_limit)

# New feature: total assets (sum of all four asset value columns)
df['Total_Assets'] = (
    df['residential_assets_value'] + df['commercial_assets_value']
    + df['luxury_assets_value'] + df['bank_asset_value']
)

# New feature: Loan-to-Income ratio (how many years of income the loan represents)
df['Loan_to_Income_Ratio'] = df['loan_amount'] / (df['income_annum'] + 1)

# New feature: Asset-to-Loan ratio (how well the loan is "backed" by assets — collateral strength)
df['Asset_to_Loan_Ratio'] = df['Total_Assets'] / (df['loan_amount'] + 1)

# New feature: High dependents flag (more than 2 dependents = higher financial burden)
df['High_Dependents'] = (df['no_of_dependents'] > 2).astype(int)



print(df[['Total_Assets', 'Loan_to_Income_Ratio', 'Asset_to_Loan_Ratio', 'High_Dependents']].head(10))


# Task 4: Encoding

# Label Encoding for education (has a natural order)
education_order = {'Not Graduate': 0, 'Graduate': 1}
df['education'] = df['education'].map(education_order)

# Label Encoding for self_employed (binary Yes/No)
df['self_employed'] = df['self_employed'].map({'Yes': 1, 'No': 0})

# Encode target: loan_status -> 1 = Approved, 0 = Rejected
df['loan_status'] = df['loan_status'].map({'Approved': 1, 'Rejected': 0})

print(df.head())
print("Columns after encoding:", df.columns.tolist())


# ---------- Task 5: Train-Test Split ----------

X = df.drop(columns=['loan_status', 'loan_id', 'cibil_score'])
# loan_id -> just a row identifier, not predictive
# cibil_score -> excluded on purpose; see note in Task 3 above
y = df['loan_status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)
print(X_train.columns.tolist())


# ---------- Task 6: Random Forest Classification ----------

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

print("Model trained successfully.")


# ---------- Task 7: Model Prediction ----------

y_pred = rf_model.predict(X_test)

comparison = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred
})
print(comparison.head(10))


# ---------- Task 8: Model Evaluation ----------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("Confusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# ---------- Task 9: Hyperparameter Tuning ----------

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best Cross-Validation F1 Score:", grid_search.best_score_)

best_rf_model = grid_search.best_estimator_
y_pred_tuned = best_rf_model.predict(X_test)

print("Tuned Accuracy:", accuracy_score(y_test, y_pred_tuned))
print("Tuned Precision:", precision_score(y_test, y_pred_tuned))
print("Tuned Recall:", recall_score(y_test, y_pred_tuned))
print("Tuned F1 Score:", f1_score(y_test, y_pred_tuned))


# ---------- Task 10: Feature Importance ----------

importances = best_rf_model.feature_importances_
feature_names = X_train.columns

feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print(feature_importance_df)

plt.figure(figsize=(8, 8))
plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'])
plt.xlabel('Importance')
plt.title('Feature Importance - Random Forest Classifier')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.close()


# ---------- Task 11: Predict New Applicant ----------

def predict_loan_approval():
    print("\nEnter applicant details:")

    no_of_dependents = int(input("Number of Dependents: "))
    education = input("Education (Graduate/Not Graduate): ").strip()
    self_employed = input("Self Employed (Yes/No): ").strip().capitalize()
    income_annum = float(input("Annual Income: "))
    loan_amount = float(input("Loan Amount Requested: "))
    loan_term = int(input("Loan Term (in years): "))
    residential_assets_value = float(input("Residential Assets Value: "))
    commercial_assets_value = float(input("Commercial Assets Value: "))
    luxury_assets_value = float(input("Luxury Assets Value: "))
    bank_asset_value = float(input("Bank Asset Value: "))

    # --- Feature Engineering (same formulas as Task 3) ---
    total_assets = residential_assets_value + commercial_assets_value + luxury_assets_value + bank_asset_value
    loan_to_income_ratio = loan_amount / (income_annum + 1)
    asset_to_loan_ratio = total_assets / (loan_amount + 1)
    high_dependents = 1 if no_of_dependents > 2 else 0

    # --- Encoding (matching Task 4 logic) ---
    education_encoded = education_order.get(education, -1)
    self_employed_encoded = 1 if self_employed == 'Yes' else 0

    # --- Build row, matching X_train's exact structure ---
    input_data = pd.DataFrame([{
        'no_of_dependents': no_of_dependents,
        'education': education_encoded,
        'self_employed': self_employed_encoded,
        'income_annum': income_annum,
        'loan_amount': loan_amount,
        'loan_term': loan_term,
        'residential_assets_value': residential_assets_value,
        'commercial_assets_value': commercial_assets_value,
        'luxury_assets_value': luxury_assets_value,
        'bank_asset_value': bank_asset_value,
        'Total_Assets': total_assets,
        'Loan_to_Income_Ratio': loan_to_income_ratio,
        'Asset_to_Loan_Ratio': asset_to_loan_ratio,
        'High_Dependents': high_dependents,
    }])

    input_data = input_data[X_train.columns]

    prediction = best_rf_model.predict(input_data)[0]
    probability = best_rf_model.predict_proba(input_data)[0]

    result = "APPROVED" if prediction == 1 else "REJECTED"
    print(f"\nLoan Status Prediction: {result}")
    print(f"Confidence — Rejected: {probability[0]*100:.2f}% | Approved: {probability[1]*100:.2f}%")

predict_loan_approval()