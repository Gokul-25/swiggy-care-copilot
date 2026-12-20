import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix

from train import get_split

FP_COST = 15    # proactive check on an order that would not have been refunded
FN_COST = 120   # refund that was not prevented

if __name__ == "__main__":
    df, X_tr, X_te, y_tr, y_te = get_split()
    model = joblib.load("models/model_v2.pkl")
    proba = model.predict_proba(X_te)[:, 1]

    rows = []
    for thr in [0.2, 0.3, 0.4, 0.5]:
        pred = (proba >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        cost = FP_COST * fp + FN_COST * fn
        rows.append([thr, tn, fp, fn, tp, round(precision, 4), round(recall, 4),
                     round(f1, 4), cost])

    table = pd.DataFrame(rows, columns=["threshold", "TN", "FP", "FN", "TP",
                                        "precision", "recall", "F1", "total_cost_INR"])
    print(table.to_markdown(index=False))
    best = table.loc[table["total_cost_INR"].idxmin()]
    print("\nCheapest threshold:", best["threshold"], "| cost INR", int(best["total_cost_INR"]))