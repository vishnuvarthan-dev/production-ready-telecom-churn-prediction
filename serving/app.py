from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from serving.schemas import CustomerInput, PredictionOutput

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT/"artifacts"/"churn_model.joblib"
app = FastAPI(title="Telecom Churn Prediction API", version="1.0.0")
bundle = None

@app.on_event("startup")
def load_model():
    global bundle
    if ARTIFACT.exists():
        bundle = joblib.load(ARTIFACT)

@app.get("/health")
def health():
    return {"status": "ok" if bundle is not None else "model_not_loaded"}

@app.post("/predict", response_model=PredictionOutput)
def predict(payload: CustomerInput):
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model artifact unavailable. Run src/train.py first.")
    try:
        row = payload.model_dump()
        frame = pd.DataFrame([row])
        # Preserve training feature order; missing values are handled by fitted imputers.
        frame = frame.reindex(columns=bundle["feature_columns"])
        probability = float(bundle["pipeline"].predict_proba(frame)[:, 1][0])
        label = int(probability >= bundle["threshold"])
        return PredictionOutput(
            prediction="Churn" if label else "No Churn",
            churn_probability=round(probability, 6),
            model=bundle["model_name"])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}")
