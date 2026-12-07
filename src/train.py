import os, json, shutil, warnings
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (f1_score, precision_score, recall_score, accuracy_score,
                             confusion_matrix, classification_report)
from src.features import FeatureBuilder, RAW_FEATURES, DERIVED_FEATURES

TARGET = "early_backwash_required"
FEATURE_SETS = {
    "E1_original_8": RAW_FEATURES,
    "E2_plus_solids": RAW_FEATURES + ["solids_load_index"],
    "E3_plus_solids_pressure": RAW_FEATURES + ["solids_load_index", "pressure_flow_ratio"],
    "E4_all_derived": RAW_FEATURES + DERIVED_FEATURES,
}

def split_one(df):
    train, temp = train_test_split(df, test_size=0.40, random_state=21, stratify=df[TARGET])
    val, test = train_test_split(temp, test_size=0.50, random_state=21, stratify=temp[TARGET])
    return train, val, test

def make_pipeline(features, model):
    prep = ColumnTransformer(
        [("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                           ("scaler", StandardScaler())]), features)],
        remainder="drop"
    )
    return Pipeline([("features", FeatureBuilder()), ("preprocess", prep), ("model", model)])

def metrics(y, pred):
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred).tolist()
    }

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    v1 = pd.read_csv("data/raw/v1.csv")
    v2 = pd.read_csv("data/raw/v2.csv")
    # Store deterministic derived features for reuse/inspection. ID and target are not features.
    from src.features import FeatureBuilder
    store_parts = []
    for version, df in [("V1", v1), ("V2", v2)]:
        x = FeatureBuilder().fit_transform(df[RAW_FEATURES])
        out = pd.concat([df[["record_id"]].reset_index(drop=True), x.reset_index(drop=True),
                         df[[TARGET]].reset_index(drop=True)], axis=1)
        out.insert(0, "dataset_version", version)
        store_parts.append(out)
    pd.concat(store_parts, ignore_index=True).to_csv("data/processed/feature_store.csv", index=False)

    v1tr, v1val, v1test = split_one(v1)
    v2tr, v2val, v2test = split_one(v2)
    train = pd.concat([v1tr, v2tr], ignore_index=True)
    val = pd.concat([v1val, v2val], ignore_index=True)
    test1, test2 = v1test.copy(), v2test.copy()
    test_all = pd.concat([test1, test2], ignore_index=True)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Water-Filter-Early-Backwash")
    rows = []
    best = None
    best_score = -1
    best_info = None

    for fs_name, features in FEATURE_SETS.items():
        candidates = [
            ("LogisticRegression", LogisticRegression(max_iter=2000, class_weight="balanced"), None),
            ("RandomForest", RandomForestClassifier(random_state=42, class_weight="balanced"), 
             {"model__n_estimators": [100, 200], "model__max_depth": [5, 10, None]}),
            ("GradientBoosting", HistGradientBoostingClassifier(random_state=42),
             {"model__learning_rate": [0.05, 0.1], "model__max_iter": [100, 200]})
        ]
        for model_name, estimator, grid in candidates:
            pipe = make_pipeline(features, estimator)
            params = {}
            if grid:
                search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=3, n_jobs=-1)
                search.fit(train[RAW_FEATURES], train[TARGET])
                fitted = search.best_estimator_
                params = search.best_params_
            else:
                fitted = pipe.fit(train[RAW_FEATURES], train[TARGET])
            val_pred = fitted.predict(val[RAW_FEATURES])
            m = metrics(val[TARGET], val_pred)
            with mlflow.start_run(run_name=f"{fs_name}_{model_name}"):
                mlflow.log_param("dataset_versions", "V1+V2")
                mlflow.log_param("feature_set", fs_name)
                mlflow.log_param("algorithm", model_name)
                for k, v in params.items():
                    mlflow.log_param(k, str(v))
                mlflow.log_metrics({k:v for k,v in m.items() if isinstance(v, float)})
                mlflow.log_dict({"confusion_matrix":m["confusion_matrix"]}, "validation_confusion_matrix.json")
            rows.append({"feature_set":fs_name, "model":model_name, **{k:v for k,v in m.items() if isinstance(v,float)}, "params":str(params)})
            if m["macro_f1"] > best_score:
                best_score = m["macro_f1"]
                best = fitted
                best_info = (fs_name, model_name, params)

    pd.DataFrame(rows).to_csv("model_comparison.csv", index=False)
    # Locked test is evaluated only after validation-based selection is complete.
    report = {"selected_feature_set":best_info[0], "selected_model":best_info[1],
              "selected_params":best_info[2], "validation_macro_f1":best_score,
              "test": {
                  "V1": metrics(test1[TARGET], best.predict(test1[RAW_FEATURES])),
                  "V2": metrics(test2[TARGET], best.predict(test2[RAW_FEATURES])),
                  "pooled": metrics(test_all[TARGET], best.predict(test_all[RAW_FEATURES]))
              }}
    with open("evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    joblib.dump(best, "models/final_pipeline.joblib")
    with mlflow.start_run(run_name="FINAL_SELECTED_MODEL"):
        mlflow.log_param("selected_feature_set", best_info[0])
        mlflow.log_param("selected_model", best_info[1])
        mlflow.log_metric("validation_macro_f1", best_score)
        mlflow.sklearn.log_model(best, artifact_path="model",
                                 registered_model_name="WaterFilterBackwashModel")
    print("Training complete. Best:", best_info, "validation macro-F1:", round(best_score, 4))
    print("Saved models/final_pipeline.joblib, model_comparison.csv, evaluation_report.json")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
