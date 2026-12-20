import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from predict import RISK_THRESHOLD
from train import get_split

if __name__ == "__main__":
    df, X_tr, X_te, y_tr, y_te = get_split()

    # ---- L1 vs L2 (liblinear solver, same strength C=0.1) ----
    print("## L1 vs L2 logistic regression (solver=saga, C=0.1)")
    coefs = {}
    for pen, ratio in [("l2", 0), ("l1", 1)]:
        pipe = make_pipeline(StandardScaler(), LogisticRegression(
            l1_ratio=ratio, solver="saga", C=0.1, max_iter=5000, random_state=42))
        pipe.fit(X_tr, y_tr)
        coefs[pen] = pd.Series(pipe[-1].coef_[0], index=X_tr.columns)
    summary = pd.DataFrame({
        "penalty": ["L2", "L1"],
        "total coefficients": [len(coefs["l2"])] * 2,
        "exactly zero": [int((coefs["l2"] == 0).sum()), int((coefs["l1"] == 0).sum())]})
    print(summary.to_markdown(index=False))
    print("\nFeatures removed by L1:", list(coefs["l1"][coefs["l1"] == 0].index))

    # ---- Random forest: OOB score + importances (tuned settings) ----
    rf = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=10,
                                oob_score=True, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    print("\nRandom Forest OOB score:", round(rf.oob_score_, 4))
    imp = pd.Series(rf.feature_importances_, index=X_tr.columns).sort_values(ascending=False)
    top10 = imp.head(10).index
    perm = permutation_importance(rf, X_te, y_te, scoring="roc_auc",
                                  n_repeats=10, random_state=42, n_jobs=-1)
    perm_s = pd.Series(perm.importances_mean, index=X_tr.columns)
    table = pd.DataFrame({
        "feature": top10,
        "impurity_importance": imp[top10].round(4).values,
        "permutation_importance_AUC_drop": perm_s[top10].round(4).values})
    print("\n## Top 10 features (impurity) with permutation importance on the test set")
    print(table.to_markdown(index=False))

    # ---- Fairness: Metro vs Tier-2, champion at RISK_THRESHOLD ----
    model = joblib.load("models/model_v2.pkl")
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= RISK_THRESHOLD).astype(int)
    tier = df.loc[X_te.index, "city_tier"]
    rows = []
    for g in ["Metro", "Tier-2"]:
        m = (tier == g).to_numpy()
        yt, yp = y_te.to_numpy()[m], pred[m]
        tp = int(((yt == 1) & (yp == 1)).sum())
        rows.append([g, int(m.sum()), int(yt.sum()), round(yp.mean(), 4),
                     round(tp / yt.sum(), 4), round(tp / yp.sum(), 4) if yp.sum() else 0.0])
    fair = pd.DataFrame(rows, columns=["group", "test orders", "positives",
                                       "share predicted risky", "recall", "precision"])
    print("\n## Fairness at RISK_THRESHOLD =", RISK_THRESHOLD)
    print(fair.to_markdown(index=False))
    print("Absolute gaps: share risky =", round(abs(rows[0][3] - rows[1][3]), 4),
          "| recall =", round(abs(rows[0][4] - rows[1][4]), 4),
          "| precision =", round(abs(rows[0][5] - rows[1][5]), 4))