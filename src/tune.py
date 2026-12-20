import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from train import get_split, make_models, metrics

if __name__ == "__main__":
    df, X_tr, X_te, y_tr, y_te = get_split()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # baseline v1: untuned logistic regression (best untuned CV score)
    base = make_models()["Logistic Regression"].fit(X_tr, y_tr)
    joblib.dump(base, "models/model_v1.pkl")

    # random forest: full grid (3 x 3 x 3 = 27 combinations)
    rf_grid = {"n_estimators": [100, 200, 300],
               "max_depth": [3, 5, 8],
               "min_samples_leaf": [1, 5, 10]}
    rf = GridSearchCV(RandomForestClassifier(random_state=42, n_jobs=1),
                      rf_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    rf.fit(X_tr, y_tr)
    n_grid = len(rf.cv_results_["params"])

    # xgboost: random search, fixed n_iter = 20
    xgb_dist = {"n_estimators": [100, 200, 300],
                "max_depth": [2, 3, 4, 5],
                "learning_rate": [0.01, 0.03, 0.05, 0.1],
                "subsample": [0.7, 0.85, 1.0],
                "colsample_bytree": [0.7, 0.85, 1.0],
                "min_child_weight": [1, 5, 10]}
    xgb = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1),
        xgb_dist, n_iter=20, cv=cv, scoring="roc_auc", random_state=42, n_jobs=-1)
    xgb.fit(X_tr, y_tr)
    n_rand = len(xgb.cv_results_["params"])

    print("## Tuning summary (scoring = roc_auc, 5-fold stratified CV on the training part)")
    rows = []
    for name, s, n in [("Random Forest (GridSearchCV)", rf, n_grid),
                       ("XGBoost (RandomizedSearchCV)", xgb, n_rand)]:
        m = metrics(y_te, s.best_estimator_.predict_proba(X_te)[:, 1])
        rows.append([name, n, n * 5, round(s.best_score_, 4), round(m["precision"], 4),
                     round(m["recall"], 4), round(m["f1"], 4), round(m["roc_auc"], 4)])
    print(pd.DataFrame(rows, columns=[
        "search", "combinations", "total fits", "best CV ROC AUC",
        "test precision", "test recall", "test F1", "test ROC AUC"]).to_markdown(index=False))
    print("\nRF best_params_:", rf.best_params_)
    print("XGB best_params_:", xgb.best_params_)

    champ_name, champ = (("Random Forest", rf) if rf.best_score_ >= xgb.best_score_
                         else ("XGBoost", xgb))
    joblib.dump(champ.best_estimator_, "models/model_v2.pkl")
    print("\nChampion (chosen by CV score, not test score):", champ_name,
          "| CV ROC AUC =", round(champ.best_score_, 4))