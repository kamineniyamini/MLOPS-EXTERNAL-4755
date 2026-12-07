import argparse
import pandas as pd
import joblib
from src.features import RAW_FEATURES

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    model = joblib.load("models/final_pipeline.joblib")
    pred = model.predict(df[RAW_FEATURES]).astype(int)
    ids = df["record_id"] if "record_id" in df.columns else [f"ROW{i+1}" for i in range(len(df))]
    pd.DataFrame({"record_id": ids, "prediction": pred}).to_csv(args.output, index=False)
    print("Saved predictions to", args.output)

if __name__ == "__main__":
    main()
