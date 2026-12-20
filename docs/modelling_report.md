# Modelling Report

## 1. Customer segments (K-Means)
Customer-level table: 1,048 customers; features orders_last_90d, avg_order_value_inr, customer_tenure_days, standardised.

| K | inertia | silhouette |
|--:|--:|--:|
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.23 | 0.5777 |
| 6 | 260.35 | 0.4919 |

**Chosen K = 3.** The silhouette score peaks at K=3 (0.70), and inertia drops sharply from K=2 to K=3 (1473.63 to 465.91) but only slowly afterwards, so the elbow is at 3. Higher K splits groups that are already tight and lowers the silhouette. Three segments are also easy to explain to a care team.

### Segment profile (K=3)
| segment | business name | customers | mean orders_last_90d | mean avg_order_value_inr | mean customer_tenure_days | refund rate (%) |
|--:|:--|--:|--:|--:|--:|--:|
| 0 | New Occasional Customers | 366 | 2.22 | 325.95 | 60.99 | 11.41 |
| 1 | Loyal Frequent Regulars | 412 | 14.00 | 278.58 | 704.57 | 9.90 |
| 2 | Big-Ticket Spenders | 270 | 5.12 | 740.00 | 510.99 | 12.78 |

Refund rate is order-level (share of orders with refund_requested = 1 for customers in that segment). Big-Ticket Spenders have the highest refund rate and Loyal Frequent Regulars the lowest. The segmentation uses all customers (a known simplification, see data_audit.md).

## 2. Train/test split
80/20 split, random_state=42, stratified on refund_requested. segment is one-hot encoded. 36 features are used.

| part | rows | no refund (0) | refund (1) | refund rate (%) |
|:--|--:|--:|--:|--:|
| train | 3200 | 2858 | 342 | 10.688 |
| test | 800 | 715 | 85 | 10.625 |

## 3. Baseline and the right metric
A model that always predicts "no refund" gets a test accuracy of **0.8938**. Accuracy is a poor measure here because only about 10.7 percent of orders are refunds, so a model that never catches a single refund still looks 89 percent accurate. Precision, recall, F1 and ROC AUC measure how well the rare refund class is found.

### Logistic regression (scaler fitted on the training part only)
Confusion matrix on the test set (threshold 0.5):

| | pred 0 | pred 1 |
|:--|--:|--:|
| actual 0 | 713 | 2 |
| actual 1 | 67 | 18 |

Precision 0.9000, recall 0.2118, F1 0.3429, ROC AUC 0.7901.

## 4. Ensembles and cross-validation
Test metrics at threshold 0.5, plus 5-fold stratified cross-validation (ROC AUC) on the training part.

| model | precision | recall | F1 | test ROC AUC | train ROC AUC | CV ROC AUC mean | CV ROC AUC std |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Logistic Regression | 0.9000 | 0.2118 | 0.3429 | 0.7901 | 0.7867 | 0.7636 | 0.0245 |
| Random Forest | 0.9412 | 0.1882 | 0.3137 | 0.7375 | 1.0000 | 0.7388 | 0.0199 |
| XGBoost | 0.7200 | 0.2118 | 0.3273 | 0.7329 | 0.9533 | 0.7396 | 0.0130 |

Random Forest out-of-bag score: 0.9041.

**Overfitting check (train AUC minus CV AUC):**
- Logistic Regression: 0.7867 vs 0.7636, a gap of 0.023. This is not overfitting; the model is stable.
- Random Forest: 1.0000 vs 0.7388, a gap of 0.261. This is clear overfitting; it memorises the training rows.
- XGBoost: 0.9533 vs 0.7396, a gap of 0.214. This is also overfitting.

At the default 0.5 threshold all three models catch only about 19 to 21 percent of refunds (low recall); the decision threshold is tuned later.

## 5. Hyperparameter tuning
Scoring metric: **ROC AUC**, with 5-fold stratified cross-validation on the training part only. ROC AUC does not depend on a cut-off and is not fooled by the 89 percent "no refund" majority, unlike accuracy. Precision and recall change with the threshold, so they are not used to choose hyperparameters.

| search | combinations evaluated | total fits (x5 folds) | best CV ROC AUC | test precision | test recall | test F1 | test ROC AUC |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Random Forest (GridSearchCV) | 27 | 135 | 0.7650 | 1.0000 | 0.1765 | 0.3000 | 0.7799 |
| XGBoost (RandomizedSearchCV, n_iter=20) | 20 | 100 | 0.7763 | 0.9444 | 0.2000 | 0.3301 | 0.7897 |

The grid search tries every combination of its grid (3 x 3 x 3 = 27), while the randomized search tries only a fixed 20 random combinations out of a much larger space (3 x 4 x 4 x 3 x 3 x 3 = 1,296).

- Random Forest best_params_: max_depth=5, min_samples_leaf=10, n_estimators=300
- XGBoost best_params_: subsample=1.0, n_estimators=200, min_child_weight=5, max_depth=2, learning_rate=0.03, colsample_bytree=1.0

**Champion: XGBoost (tuned)**, chosen by its higher cross-validated score (0.7763 vs 0.7650), not by its test score. Tuning removed most of the overfitting seen earlier (shallow trees: depth 2, low learning rate).

## 6. Model versions
- model_v1.pkl: untuned logistic regression (best untuned CV ROC AUC, 0.7636).
- model_v2.pkl: tuned XGBoost champion (CV ROC AUC 0.7763).

## 7. Decision threshold with a cost
Champion: tuned XGBoost (model_v2). Cost model: each false positive costs INR 15 (a proactive check on an order that would not have been refunded); each false negative costs INR 120 (a refund that was not prevented). Test set: 800 orders, 85 refunds.

| threshold | TN | FP | FN | TP | precision | recall | F1 | total cost (INR) |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.2 | 651 | 64 | 46 | 39 | 0.3786 | 0.4588 | 0.4149 | 6480 |
| 0.3 | 697 | 18 | 59 | 26 | 0.5909 | 0.3059 | 0.4031 | 7350 |
| 0.4 | 711 | 4 | 64 | 21 | 0.8400 | 0.2471 | 0.3818 | 7740 |
| 0.5 | 714 | 1 | 68 | 17 | 0.9444 | 0.2000 | 0.3301 | 8175 |

**Chosen RISK_THRESHOLD = 0.2** (cheapest, INR 6,480). A missed refund costs 8 times a wasted check, so a low cut-off pays off. Limitation: this decision was made on the test set, which is the one allowed exception in this project, so the cost figures are slightly optimistic. Only the four thresholds required by the brief were tested; a value below 0.2 was not checked.

## 8. Regularization: L1 vs L2
Logistic regression on standardised features, solver `saga` (it supports both penalties; the default lbfgs cannot do L1), same strength C = 0.1. L2 is `l1_ratio=0`, L1 is `l1_ratio=1`.

| penalty | total coefficients | exactly zero |
|:--|--:|--:|
| L2 | 36 | 0 |
| L1 | 36 | 24 |

L1 kept 12 features: order_hour, items_count, actual_delivery_min, restaurant_rating, orders_last_90d, avg_order_value_inr, delay_min, and the dummies cuisine_category_Biryani, Chinese, Desserts, Fast Food and payment_mode_UPI.
L1 removed 24 features: order_value_inr, delivery_distance_km, promised_eta_min, customer_age, customer_tenure_days, is_high_value_order, order_month, order_dayofweek, is_weekend, delay_ratio, value_per_item, membership_level_code, city_tier_Metro, city_tier_Tier-2, cuisine_category_North Indian, cuisine_category_South Indian, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_Wallet, weather_Clear, weather_Rain, segment_0, segment_1, segment_2.

## 9. Feature importance (random forest with the tuned settings)
Random Forest out-of-bag score: 0.9044. Permutation importance is measured on the test set with scoring="roc_auc" (drop in AUC when the column is shuffled; for reporting only, nothing was chosen from it).

| feature | impurity importance | permutation importance (AUC drop) |
|:--|--:|--:|
| delay_min | 0.2659 | 0.0344 |
| delay_ratio | 0.2361 | 0.0435 |
| actual_delivery_min | 0.2036 | 0.0164 |
| restaurant_rating | 0.0440 | 0.0209 |
| order_hour | 0.0327 | -0.0050 |
| delivery_distance_km | 0.0297 | -0.0016 |
| value_per_item | 0.0236 | 0.0007 |
| promised_eta_min | 0.0214 | -0.0025 |
| order_value_inr | 0.0181 | -0.0013 |
| customer_tenure_days | 0.0174 | 0.0015 |

The top features make business sense: late deliveries (delay_min, delay_ratio, actual_delivery_min) and poor restaurant ratings are the classic reasons a customer asks for a refund. Permutation importance shows that only delay_min, delay_ratio, actual_delivery_min and restaurant_rating carry real signal (AUC drops of 0.016 to 0.044). The other six (order_hour, delivery_distance_km, value_per_item, promised_eta_min, order_value_inr, customer_tenure_days) have a permutation importance between -0.005 and +0.0015, which is indistinguishable from zero, so they ranked high on impurity only because trees can split on many values of numeric columns.

## 10. Fairness check (Metro vs Tier-2)
Champion (tuned XGBoost) at RISK_THRESHOLD = 0.2 on the test set.

| group | test orders | positives | share predicted risky | recall | precision |
|:--|--:|--:|--:|--:|--:|
| Metro | 634 | 67 | 0.1120 | 0.4478 | 0.4225 |
| Tier-2 | 166 | 18 | 0.1928 | 0.5000 | 0.2812 |

Absolute gaps: share predicted risky 0.0808, recall 0.0522, precision 0.1413.
- **Demographic parity (0.0808):** acceptable. Tier-2 orders really are riskier here (higher refund rate and longer delays in the data), so flagging more of them is not unfair by itself.
- **Recall gap (0.0522):** acceptable. The model finds refunds about equally well in both groups.
- **Precision gap (0.1413):** not fully acceptable. Tier-2 customers get more unnecessary checks (precision 0.28 vs 0.42).
- **Mitigation to try:** a separate decision threshold for each group, chosen on training data, so the false-alarm rate is closer to equal.
- **Caveat:** Tier-2 has only 18 positive test orders, so these gaps are indicative only.