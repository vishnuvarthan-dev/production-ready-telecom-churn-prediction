import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, average_precision_score, roc_auc_score,
                             confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Churn"
ID_COL = "customerID"

def load_data(path):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=[TARGET]).copy()
    X = df.drop(columns=[TARGET, ID_COL], errors="ignore")
    y = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    return X, y

def build_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ])

def score_at_threshold(y_true, probabilities, threshold):
    pred = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist()
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT/"data"/"WA_Fn-UseC_-Telco-Customer-Churn.csv"))
    args = parser.parse_args()

    X, y = load_data(args.data)
    # Stratified 70/15/15 split; preprocessing is fitted only within each training pipeline.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

    models = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1)
    }

    validation_results = {}
    fitted = {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", build_preprocessor(X_train)),
                         ("model", estimator)])
        pipe.fit(X_train, y_train)
        probabilities = pipe.predict_proba(X_val)[:, 1]
        validation_results[name] = score_at_threshold(y_val, probabilities, 0.50)
        fitted[name] = pipe

    # Choose model by validation PR-AUC; select F1-maximizing threshold on validation only.
    selected_name = max(
        [n for n in validation_results if n != "dummy"],
        key=lambda n: validation_results[n]["pr_auc"])
    selected_pipe = fitted[selected_name]
    val_prob = selected_pipe.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.10, 0.90, 81)
    best_threshold = max(
        thresholds, key=lambda t: f1_score(y_val, val_prob >= t, zero_division=0))

    test_prob = selected_pipe.predict_proba(X_test)[:, 1]
    test_metrics = score_at_threshold(y_test, test_prob, best_threshold)

    artifacts = ROOT/"artifacts"
    reports = ROOT/"reports"
    artifacts.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)
    joblib.dump({"pipeline": selected_pipe, "threshold": float(best_threshold),
                 "model_name": selected_name, "feature_columns": X.columns.tolist()},
                artifacts/"churn_model.joblib")
    # Reference features support later PSI comparison; target and identifier are excluded.
    X_train.to_csv(artifacts/"reference_data.csv", index=False)

    summary = {
        "dataset_rows": int(len(X)), "feature_count": int(X.shape[1]),
        "train_rows": int(len(X_train)), "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "churn_rate": float(y.mean()),
        "validation_metrics": validation_results,
        "selected_model": selected_name,
        "selected_threshold": float(best_threshold),
        "test_metrics": test_metrics,
        "split_strategy": "Stratified random 70/15/15; snapshot dataset has no reliable event timestamp."
    }
    (reports/"metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
