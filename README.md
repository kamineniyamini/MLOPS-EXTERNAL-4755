# Water Filter Early Backwash – MLOps

## Quick start (Windows PowerShell)
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
```

## Run MLflow
```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```
Open http://127.0.0.1:5000

## Run Prefect workflow
```powershell
python prefect_flow.py
```

## Run API
```powershell
uvicorn api.main:app --reload
```
Test GET http://127.0.0.1:8000/health and POST http://127.0.0.1:8000/predict using Postman or Python requests.

## Batch prediction
```powershell
python src/predict.py --input data/new_data.csv --output predictions.csv
```

## Notes
- V1: 800 rows, seed 42. V2: 400 rows, seed 43.
- Each version is split independently with random_state=21 and stratification.
- Validation macro-F1 selects the final pipeline. Locked test sets are evaluated afterward.
- The final fitted feature + preprocessing + model pipeline is saved in models/final_pipeline.joblib.
- Feature store is data/processed/feature_store.csv.
- MLflow local tracking database is mlflow.db.
- `record_id` is retained for output and never used as a model input.

## Three API demonstrations (two valid + one invalid)
Keep the API running in one terminal, then open a second terminal and run:
```powershell
python api_client_test.py
```
This uses Python Requests (not Swagger UI) and prints two valid predictions plus one HTTP 422 invalid-input response.
