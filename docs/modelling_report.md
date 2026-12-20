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