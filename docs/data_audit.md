# Data Audit

## Environment
Python 3.14.5, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0.

## Raw orders audit (data/raw/orders.csv)
- Shape: 4080 rows x 21 columns
- Fully duplicated rows: 80
- Missing values: restaurant_rating = 169, customer_age = 195, all other columns = 0

### Data types
| column | dtype |
|:--|:--|
| order_id | str |
| customer_id | str |
| order_date | str |
| order_hour | int64 |
| city | str |
| city_tier | str |
| cuisine_category | str |
| membership_level | str |
| payment_mode | str |
| weather | str |
| items_count | int64 |
| order_value_inr | int64 |
| delivery_distance_km | float64 |
| promised_eta_min | int64 |
| actual_delivery_min | int64 |
| restaurant_rating | float64 |
| customer_age | float64 |
| customer_tenure_days | int64 |
| orders_last_90d | int64 |
| avg_order_value_inr | int64 |
| refund_requested | int64 |

### Missing values per column
| column | missing |
|:--|--:|
| restaurant_rating | 169 |
| customer_age | 195 |
| all other 19 columns | 0 |

### Numeric summary (df.describe())
|       | order_hour | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
|:------|-----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|
| count | 4080 | 4080 | 4080 | 4080 | 4080 | 4080 | 3911 | 3885 | 4080 | 4080 | 4080 | 4080 |
| mean | 17.28 | 3.59 | 397.34 | 4.13 | 36.51 | 50.96 | 4.08 | 40.8 | 557.57 | 10.91 | 370.72 | 0.11 |
| std | 3.78 | 1.58 | 370.4 | 2.37 | 9.92 | 18.84 | 0.49 | 13.89 | 293.42 | 5.78 | 184.17 | 0.31 |
| min | 10 | 1 | 95 | 0.4 | 15 | 13 | 2.5 | 18 | 3 | 1 | 156 | 0 |
| 25% | 14 | 2 | 244.75 | 2.4 | 29 | 39 | 3.7 | 28 | 417.75 | 5 | 262 | 0 |
| 50% | 18 | 3 | 312 | 3.7 | 35 | 49 | 4.1 | 41 | 588 | 13 | 298.5 | 0 |
| 75% | 20 | 5 | 430 | 5.4 | 42 | 59 | 4.4 | 53 | 755 | 15 | 355 | 0 |
| max | 23 | 9 | 8874 | 14 | 80 | 290 | 5 | 65 | 1309 | 22 | 963 | 1 |

## Cleaning choices (clean_orders)
- **Duplicates:** removed the 80 exact duplicate rows, keeping the first. The same order must not be counted twice, or the model would see it twice and the refund rate would be distorted. This leaves 4,000 unique orders.
- **order_date:** converted from text to a real datetime using the explicit format %d-%m-%Y. An explicit format stops pandas from guessing day and month the wrong way round (for example 05-03-2026).
- **restaurant_rating:** missing values filled with the **median**. Ratings are bounded (2.5 to 5.0) and slightly skewed, and the median is not pulled by extreme values.
- **customer_age:** missing values filled with the **median**. It keeps the typical age and cannot create impossible values, and age is only a weak signal here.
- **Outliers:** order_value_inr outliers are flagged in a new boolean column is_high_value_order using the 1.5 x IQR rule, not deleted. The IQR rule flags 410 orders (about 10 percent), far more than the 8 injected extreme values, so many flagged orders are genuine large orders from high-spending customers. Deleting them would throw away real customers and bias the refund model against big orders. A flag keeps the information and lets the model decide.

## Feature engineering choices (build_features)
- **distance_band edges:** manually chosen bins (0, 2], (2, 4], (4, 6], (6, 10], (10, 15] with labels 0-2km, 2-4km, 4-6km, 6-10km, 10km+. They cover the full range of delivery_distance_km (0.4 to 14), and every row lands in a band (0 missing).
- **membership_level_code:** explicit mapping Basic = 0, Silver = 1, Gold = 2. An alphabetical integer encoding would give Basic = 0, Gold = 1, Silver = 2, which puts Gold below Silver. A model would then treat Silver as the highest membership level, which is the wrong order.
- **One-hot columns:** city_tier, cuisine_category, payment_mode and weather are nominal (no natural order), so each category gets its own 0/1 column.
- **No scaling in build_features:** scaling uses statistics (mean, standard deviation) of the data. If we scaled the full table here, information from the test rows would leak into the training data. Scaling is done later inside modelling, fitted on the training part only, which keeps the test set honest.
- **Known simplification:** the cleaning statistics in Part A (the median fills and the IQR fences) and the segmentation in Part B are computed on all rows, not only the training rows. This is a small leak that we accept by design in this project.

## Result
clean_orders returns 4,000 rows, 0 missing values, unique order_id, and 22 columns (21 original plus is_high_value_order). Saved to data/processed/orders_clean.csv.