import joblib
import pandas as pd

from features import build_features
from train import NUMERIC, ONE_HOT

RISK_THRESHOLD = 0.2          # cheapest threshold in the cost table (INR 6,480)
SEGMENT_COLS = ["segment_0", "segment_1", "segment_2"]
FEATURE_COLS = NUMERIC + ONE_HOT + SEGMENT_COLS
_SEGMENTS = None


def load_model(version):
    """Load 'v1' or 'v2' from models/."""
    return joblib.load(f"models/model_{version}.pkl")


def _segment_map():
    global _SEGMENTS
    if _SEGMENTS is None:
        seg = pd.read_csv("data/processed/customer_segments.csv")
        _SEGMENTS = dict(zip(seg["customer_id"], seg["segment"]))
    return _SEGMENTS


def _make_X(df):
    df = df.copy()
    if "is_high_value_order" not in df.columns:
        df["is_high_value_order"] = False
    feats = build_features(df)
    feats["segment"] = feats["customer_id"].map(_segment_map())
    feats = pd.concat([feats, pd.get_dummies(feats["segment"], prefix="segment", dtype=int)], axis=1)
    return feats.reindex(columns=FEATURE_COLS, fill_value=0).astype(float)


def predict_one(order_dict, version="v2"):
    X = _make_X(pd.DataFrame([order_dict]))
    p = float(load_model(version).predict_proba(X)[:, 1][0])
    return {"risk_probability": p, "threshold": RISK_THRESHOLD, "high_risk": p >= RISK_THRESHOLD}


def predict_batch(input_csv, output_csv, version="v2"):
    df = pd.read_csv(input_csv)
    p = load_model(version).predict_proba(_make_X(df))[:, 1]
    out = df[["order_id"]].copy() if "order_id" in df.columns else pd.DataFrame(index=df.index)
    out["risk_probability"] = p
    out["high_risk"] = (p >= RISK_THRESHOLD).astype(int)
    out.to_csv(output_csv, index=False)
    return out


if __name__ == "__main__":
    df = pd.read_csv("data/processed/orders_clean.csv")
    batch = predict_batch("data/processed/orders_clean.csv", "data/processed/risk_scores.csv")
    diffs = []
    for i in range(20):
        one = predict_one(df.iloc[i].drop("refund_requested").to_dict())
        diffs.append(abs(one["risk_probability"] - batch["risk_probability"].iloc[i]))
    print("RISK_THRESHOLD:", RISK_THRESHOLD)
    print("Flagged high risk:", int(batch["high_risk"].sum()), "of", len(batch))
    print("Max |predict_one - predict_batch| over 20 orders:", max(diffs))
    print("v1 loads:", type(load_model("v1")).__name__, "| v2 loads:", type(load_model("v2")).__name__)