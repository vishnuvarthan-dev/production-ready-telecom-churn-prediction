# Production-Ready Telecom Customer Churn Prediction

An end-to-end ML engineering mini-system that predicts whether a telecom customer is likely to churn.

## Problem
Binary classification using the IBM Telco Customer Churn dataset (7,043 rows, 21 columns). `Churn` is the target. `customerID` is an identifier and is excluded from model features.

**Dataset limitation:** this public dataset is a customer snapshot and does not provide a reliable historical prediction timestamp. Therefore, this project uses stratified random partitions, not a temporal split. Results demonstrate a reproducible classification pipeline, not a proven historical early-warning system.

## Models
1. DummyClassifier (most-frequent baseline)
2. LogisticRegression (class_weight=balanced)
3. RandomForestClassifier (class_weight=balanced_subsample)

Preprocessing is fitted inside a scikit-learn Pipeline on the training partition only. Numeric features are median-imputed and standardized; categorical features are most-frequent-imputed and one-hot encoded with unknown categories ignored.

## Quickstart (Windows PowerShell)
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/train.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

Training writes model artifacts and metrics under `artifacts/` and `reports/`.

## Run API
```powershell
uvicorn serving.app:app --reload
```
Open `http://127.0.0.1:8000/docs`. Endpoints: `GET /health`, `POST /predict`.

Example (Windows PowerShell):

```powershell
$body = @{
    gender = "Female"
    SeniorCitizen = 0
    Partner = "Yes"
    Dependents = "No"
    tenure = 12
    PhoneService = "Yes"
    MultipleLines = "No"
    InternetService = "DSL"
    OnlineSecurity = "No"
    OnlineBackup = "Yes"
    DeviceProtection = "No"
    TechSupport = "No"
    StreamingTV = "No"
    StreamingMovies = "No"
    Contract = "Month-to-month"
    PaperlessBilling = "Yes"
    PaymentMethod = "Electronic check"
    MonthlyCharges = 75
    TotalCharges = 900
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

## Batch scoring
```powershell
python serving/predict_batch.py --input data/new_customers.csv --output reports/predictions.csv
```

## Benchmark
Start the API, then in another terminal:
```powershell
python src/benchmark.py --requests 200
```
Reports p50, p95 and p99 request latency. Results depend on hardware and local environment.

## Drift monitoring
```powershell
python src/drift_monitor.py --input data/new_customers.csv
```
Uses Population Stability Index (PSI) against the training reference sample. This is a monitoring signal, not proof of model degradation. Suggested operational policy: PSI < 0.10 low; 0.10–0.20 investigate; > 0.20 alert and review data/model before retraining.

## Tests
```powershell
pytest -q
```

## Repository contents
- `src/train.py`: leak-free split, preprocessing, training, validation-based model selection, test evaluation.
- `serving/app.py`: FastAPI inference service.
- `serving/predict_batch.py`: batch scoring CLI.
- `src/benchmark.py`: API latency benchmark.
- `src/drift_monitor.py`: PSI monitoring.
- `tests/`: basic inference tests.

## Reproducibility
Install the pinned dependencies and follow the commands above. Place the Kaggle CSV at the path shown. The dataset is not committed to the public repository; see `data/README.md`.
