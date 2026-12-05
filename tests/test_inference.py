from pathlib import Path
import joblib
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def test_artifact_and_prediction():
    artifact=ROOT/"artifacts"/"churn_model.joblib"
    if not artifact.exists():
        import pytest
        pytest.skip("Run python src/train.py before tests")
    bundle=joblib.load(artifact)
    ref=pd.read_csv(ROOT/"artifacts"/"reference_data.csv")
    sample=ref.head(2)
    probs=bundle["pipeline"].predict_proba(sample)[:,1]
    assert len(probs)==2
    assert ((probs>=0)&(probs<=1)).all()
