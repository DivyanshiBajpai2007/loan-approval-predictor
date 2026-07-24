"""
Trains the Random Forest loan approval model and saves all artifacts
(model, feature columns, metrics, feature importances) to model_artifacts/
so the Streamlit app (app.py) can load them instantly instead of
retraining on every run.

Run this once locally whenever loan_approval_dataset.csv changes:
    python train_model.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split, GridSearchCV

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "model_artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)

EDUCATION_ORDER = {"Not Graduate": 0, "Graduate": 1}


def load_and_clean_data(path=None):
    if path is None:
        path = os.path.join(BASE_DIR, "loan_approval_dataset.csv")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    text_cols = df.select_dtypes(include="str").columns
    for col in text_cols:
        df[col] = df[col].str.strip()

    df = df.drop_duplicates().reset_index(drop=True)

    # Cap outliers on income and loan amount using IQR method
    for col in ["income_annum", "loan_amount"]:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        upper_limit = Q3 + 1.5 * IQR
        df[col] = df[col].clip(upper=upper_limit)

    return df


def engineer_features(df):
    df = df.copy()
    df["Total_Assets"] = (
        df["residential_assets_value"] + df["commercial_assets_value"]
        + df["luxury_assets_value"] + df["bank_asset_value"]
    )
    df["Loan_to_Income_Ratio"] = df["loan_amount"] / (df["income_annum"] + 1)
    df["Asset_to_Loan_Ratio"] = df["Total_Assets"] / (df["loan_amount"] + 1)
    df["High_Dependents"] = (df["no_of_dependents"] > 2).astype(int)
    return df


def encode(df):
    df = df.copy()
    df["education"] = df["education"].map(EDUCATION_ORDER)
    df["self_employed"] = df["self_employed"].map({"Yes": 1, "No": 0})
    df["loan_status"] = df["loan_status"].map({"Approved": 1, "Rejected": 0})
    return df


def main():
    print("Loading and cleaning data...")
    df = load_and_clean_data()
    df = engineer_features(df)
    df = encode(df)

    # cibil_score is included: it is the single strongest predictor in this
    # dataset (credit history is the standard basis for real loan decisions),
    # so dropping it would throw away most of the model's real signal.
    X = df.drop(columns=["loan_status", "loan_id"])
    y = df["loan_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training baseline Random Forest...")
    baseline_model = RandomForestClassifier(n_estimators=100, random_state=42)
    baseline_model.fit(X_train, y_train)
    baseline_pred = baseline_model.predict(X_test)

    print("Running GridSearchCV hyperparameter tuning...")
    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }
    grid_search = GridSearchCV(
        estimator=RandomForestClassifier(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    metrics = {
        "baseline": {
            "accuracy": accuracy_score(y_test, baseline_pred),
            "precision": precision_score(y_test, baseline_pred),
            "recall": recall_score(y_test, baseline_pred),
            "f1": f1_score(y_test, baseline_pred),
        },
        "tuned": {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
        },
        "best_params": grid_search.best_params_,
        "best_cv_f1": grid_search.best_score_,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "class_balance": y.value_counts(normalize=True).to_dict(),
    }

    feature_importance_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": best_model.feature_importances_,
    }).sort_values(by="Importance", ascending=False)

    print("\nTuned test metrics:")
    for k, v in metrics["tuned"].items():
        print(f"  {k}: {v:.4f}")
    print("\nBest params:", grid_search.best_params_)
    print("\nFeature importance:\n", feature_importance_df)

    # Save artifacts
    joblib.dump(best_model, os.path.join(ARTIFACT_DIR, "loan_model.joblib"))
    feature_importance_df.to_csv(
        os.path.join(ARTIFACT_DIR, "feature_importance.csv"), index=False
    )
    with open(os.path.join(ARTIFACT_DIR, "feature_columns.json"), "w") as f:
        json.dump(list(X_train.columns), f, indent=2)
    with open(os.path.join(ARTIFACT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    with open(os.path.join(ARTIFACT_DIR, "education_order.json"), "w") as f:
        json.dump(EDUCATION_ORDER, f, indent=2)

    print(f"\nArtifacts saved to {ARTIFACT_DIR}/")


if __name__ == "__main__":
    main()
