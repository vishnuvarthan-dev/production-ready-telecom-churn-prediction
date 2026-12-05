import argparse
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    bundle = joblib.load(ROOT/"artifacts"/"churn_model.joblib")
    df = pd.read_csv(args.input)
    ids = df["customerID"] if "customerID" in df else pd.Series(range(1, len(df)+1))
    X = df.drop(columns=["customerID", "Churn"], errors="ignore")
    X["TotalCharges"] = pd.to_numeric(X.get("TotalCharges"), errors="coerce")
    X = X.reindex(columns=bundle["feature_columns"])
    probs = bundle["pipeline"].predict_proba(X)[:, 1]
    out = pd.DataFrame({
        "record_id": ids,
        "churn_probability": probs,
        "prediction": ["Churn" if p >= bundle["threshold"] else "No Churn" for p in probs]
    })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Scored {len(out)} records -> {args.output}")
if __name__ == "__main__":
    main()
