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