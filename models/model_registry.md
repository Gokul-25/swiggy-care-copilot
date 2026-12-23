# Model Registry

| version | file | training data | model type | key hyperparameters | test ROC AUC | test F1 | date |
|:--|:--|:--|:--|:--|--:|--:|:--|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv (80% train split) | Logistic Regression with StandardScaler (untuned baseline) | max_iter=1000, default C=1.0, random_state=42 | 0.7901 | 0.3429 (threshold 0.5) | 2026-12-20 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv (80% train split) | XGBoost (tuned champion, RandomizedSearchCV n_iter=20) | n_estimators=200, max_depth=2, learning_rate=0.03, subsample=1.0, colsample_bytree=1.0, min_child_weight=5 | 0.7897 | 0.3301 (threshold 0.5); 0.4149 at RISK_THRESHOLD 0.2 | 2026-12-20 |

v2 was chosen as champion by cross-validated ROC AUC (0.7763 vs 0.7650 for the tuned random forest), not by test score. RISK_THRESHOLD = 0.2 (see docs/modelling_report.md section 7).