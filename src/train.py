import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

NUMERIC = ["order_hour", "items_count", "order_value_inr", "delivery_distance_km",
           "promised_eta_min", "actual_delivery_min", "restaurant_rating", "customer_age",
           "customer_tenure_days", "orders_last_90d", "avg_order_value_inr",
           "is_high_value_order", "order_month", "order_dayofweek", "is_weekend",
           "delay_min", "delay_ratio", "value_per_item", "membership_level_code"]
ONE_HOT = ["city_tier_Metro", "city_tier_Tier-2", "cuisine_category_Biryani",
           "cuisine_category_Chinese", "cuisine_category_Desserts",
           "cuisine_category_Fast Food", "cuisine_category_North Indian",
           "cuisine_category_South Indian", "payment_mode_Card",
           "payment_mode_Cash on Delivery", "payment_mode_UPI", "payment_mode_Wallet",
           "weather_Clear", "weather_Rain"]


def load_data():
    df = pd.read_csv("data/processed/orders_model.csv")
    seg = pd.get_dummies(df["segment"], prefix="segment", dtype=int)
    X = pd.concat([df[NUMERIC + ONE_HOT].astype(float), seg], axis=1)
    return df, X, df["refund_requested"]


def get_split():
    df, X, y = load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    return df, X_tr, X_te, y_tr, y_te


def metrics(y_true, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {"precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, proba)}


def make_models():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, oob_score=True, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.1,
            eval_metric="logloss", random_state=42),
    }


if __name__ == "__main__":
    df, X_tr, X_te, y_tr, y_te = get_split()
    print("## Split")
    print(pd.DataFrame({
        "part": ["train", "test"],
        "rows": [len(y_tr), len(y_te)],
        "no_refund (0)": [int((y_tr == 0).sum()), int((y_te == 0).sum())],
        "refund (1)": [int(y_tr.sum()), int(y_te.sum())],
        "refund_rate_pct": [round(y_tr.mean() * 100, 3), round(y_te.mean() * 100, 3)],
    }).to_markdown(index=False))
    print("\nFeatures used:", X_tr.shape[1])

    print("\n## Baseline: always predict no refund")
    print("Test accuracy:", round(1 - y_te.mean(), 4))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, model in make_models().items():
        scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="roc_auc")
        model.fit(X_tr, y_tr)
        p_te = model.predict_proba(X_te)[:, 1]
        p_tr = model.predict_proba(X_tr)[:, 1]
        m = metrics(y_te, p_te)
        rows.append([name, round(m["precision"], 4), round(m["recall"], 4),
                     round(m["f1"], 4), round(m["roc_auc"], 4),
                     round(roc_auc_score(y_tr, p_tr), 4),
                     round(scores.mean(), 4), round(scores.std(), 4)])
        if name == "Logistic Regression":
            cm = confusion_matrix(y_te, (p_te >= 0.5).astype(int))
            print("\n## Logistic Regression confusion matrix (test, threshold 0.5)")
            print(pd.DataFrame(cm, index=["actual 0", "actual 1"],
                               columns=["pred 0", "pred 1"]).to_markdown())
        if name == "Random Forest":
            print("\nRandom Forest OOB score:", round(model.oob_score_, 4))

    print("\n## All models (test metrics at threshold 0.5, plus cross-validation)")
    print(pd.DataFrame(rows, columns=[
        "model", "precision", "recall", "f1", "test_roc_auc",
        "train_roc_auc", "cv_roc_auc_mean", "cv_roc_auc_std"]).to_markdown(index=False))