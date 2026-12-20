# EDA Findings

All numbers come from data/processed/orders_clean.csv (4,000 orders, after cleaning).

## (a) Five-number summary
|                      |   min |    Q1 |   median |    Q3 |   max |
|:---------------------|------:|------:|---------:|------:|------:|
| order_value_inr      |  95   | 245   |    311   | 429   |  8874 |
| delivery_distance_km |   0.4 |   2.4 |      3.7 |   5.4 |    14 |
| actual_delivery_min  |  13   |  39   |     49   |  59   |   290 |
| restaurant_rating    |   2.5 |   3.8 |      4.1 |   4.4 |     5 |

Skewness: {'order_value_inr': 12.59, 'delivery_distance_km': 1.06, 'actual_delivery_min': 2.6, 'restaurant_rating': -0.14}

**Most skewed: order_value_inr** (skewness 12.59). A few very large values stretch the long right tail far above the median, which pulls the mean upward.

## (b) Outliers by the 1.5 x IQR rule
| column               |   lower_fence |   upper_fence |   outliers |
|:---------------------|--------------:|--------------:|-----------:|
| order_value_inr      |         -31   |         705   |        410 |
| delivery_distance_km |          -2.1 |           9.9 |        105 |
| actual_delivery_min  |           9   |          89   |        105 |
| restaurant_rating    |           2.9 |           5.3 |         23 |

## (c) Correlation with refund_requested (sorted by absolute value)
|                      |   correlation |
|:---------------------|--------------:|
| actual_delivery_min  |        0.3323 |
| restaurant_rating    |       -0.12   |
| order_hour           |        0.0784 |
| items_count          |        0.0503 |
| avg_order_value_inr  |        0.0366 |
| orders_last_90d      |       -0.0364 |
| customer_tenure_days |       -0.0175 |
| delivery_distance_km |        0.0161 |
| promised_eta_min     |        0.0143 |
| customer_age         |       -0.0072 |
| order_value_inr      |        0.0032 |

## (d) Refund rate (percent of orders with refund_requested = 1)
### By city_tier
| city_tier   |   refund_rate_pct |
|:------------|------------------:|
| Metro       |             10.05 |
| Tier-2      |             13.1  |

### By payment_mode
| payment_mode     |   refund_rate_pct |
|:-----------------|------------------:|
| Card             |             10.77 |
| Cash on Delivery |             12.1  |
| UPI              |             10.06 |
| Wallet           |             11.33 |

### By weather
| weather   |   refund_rate_pct |
|:----------|------------------:|
| Clear     |              9.72 |
| Rain      |             14.68 |
