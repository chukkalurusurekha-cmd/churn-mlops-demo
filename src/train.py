"""Train several models, track each run in MLflow, save the best one."""
import json
import joblib
import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURES = ["tenure", "monthly_charges", "support_calls", "contract_months"]
TARGET = "churn"

PARAM_GRID = [
    {"n_estimators": 50, "max_depth": 3},
    {"n_estimators": 100, "max_depth": 5},
    {"n_estimators": 200, "max_depth": 8},
]


def main():
    df = pd.read_csv("data/train.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42, stratify=df[TARGET]
    )

    mlflow.set_experiment("churn-demo")
    best = {"auc": -1, "model": None, "params": None}

    for params in PARAM_GRID:
        with mlflow.start_run():
            model = RandomForestClassifier(**params, random_state=42)
            model.fit(X_train, y_train)

            preds = model.predict(X_test)
            proba = model.predict_proba(X_test)[:, 1]
            metrics = {
                "accuracy": accuracy_score(y_test, preds),
                "f1": f1_score(y_test, preds),
                "auc": roc_auc_score(y_test, proba),
            }

            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            print(f"{params} -> AUC {metrics['auc']:.3f}  F1 {metrics['f1']:.3f}")

            if metrics["auc"] > best["auc"]:
                best = {"auc": metrics["auc"], "model": model, "params": params}

    joblib.dump(best["model"], "models/model.joblib")
    with open("models/model_info.json", "w") as f:
        json.dump({"auc": best["auc"], "params": best["params"], "features": FEATURES}, f, indent=2)
    print(f"\nBest model saved to models/model.joblib (AUC {best['auc']:.3f}, params {best['params']})")


if __name__ == "__main__":
    main()
