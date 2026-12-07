# Predicting Early Filter Backwash Requirement – Report

## 1. Objective
Predict whether a water filter needs early backwashing from operating conditions.

## 2. Architecture
Synthetic data → preprocessing and feature engineering → feature store → model training and tuning → MLflow → Prefect / GitHub Actions → FastAPI.

## 3. Dataset
V1: 800 rows, seed 42. V2: 400 rows, seed 43. Both are split independently into 60% train, 20% validation and 20% locked test (seed 21).

## 4. Feature engineering
- solids_load_index = inlet_turbidity × flow_rate
- pressure_flow_ratio = differential_pressure / flow_rate
- filter_usage_index = hours_since_backwash × filter_media_age

## 5. Experiments and model comparison
Insert `model_comparison.csv` results here.

## 6. Final evaluation
Insert V1, V2 and pooled results from `evaluation_report.json`.

## 7. MLflow
Insert screenshots of experiments and registered model.

## 8. Prefect and CI
Insert Prefect run screenshot and GitHub Actions successful run screenshot.

## 9. API tests
Insert two successful prediction requests and one invalid request screenshot.

## 10. Conclusion
State the selected model and its measured validation/test performance. Do not invent metrics.
