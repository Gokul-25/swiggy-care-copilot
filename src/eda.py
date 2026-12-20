import pandas as pd

df = pd.read_csv("data/processed/orders_clean.csv")
cols = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]

# (a) five-number summary + skewness
five = df[cols].quantile([0, 0.25, 0.5, 0.75, 1]).T
five.columns = ["min", "Q1", "median", "Q3", "max"]
skew = df[cols].skew()
top = skew.abs().idxmax()

# (b) outliers by 1.5 x IQR
out_rows = []
for c in cols:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n = int(((df[c] < lo) | (df[c] > hi)).sum())
    out_rows.append([c, round(lo, 2), round(hi, 2), n])
outliers = pd.DataFrame(out_rows, columns=["column", "lower_fence", "upper_fence", "outliers"])

# (c) correlation with refund_requested
corr = df.select_dtypes("number").corr()["refund_requested"].drop("refund_requested")
corr = corr.reindex(corr.abs().sort_values(ascending=False).index).round(4)

# (d) refund rate by group
def rate(col):
    r = df.groupby(col)["refund_requested"].mean().mul(100).round(2)
    return r.rename("refund_rate_pct").to_frame()

md = f"""# EDA Findings

All numbers come from data/processed/orders_clean.csv (4,000 orders, after cleaning).

## (a) Five-number summary
{five.round(2).to_markdown()}

Skewness: {skew.round(2).to_dict()}

**Most skewed: {top}** (skewness {skew[top]:.2f}). A few very large values stretch the long right tail far above the median, which pulls the mean upward.

## (b) Outliers by the 1.5 x IQR rule
{outliers.to_markdown(index=False)}

## (c) Correlation with refund_requested (sorted by absolute value)
{corr.to_frame("correlation").to_markdown()}

## (d) Refund rate (percent of orders with refund_requested = 1)
### By city_tier
{rate("city_tier").to_markdown()}

### By payment_mode
{rate("payment_mode").to_markdown()}

### By weather
{rate("weather").to_markdown()}
"""
with open("docs/eda_findings.md", "w", encoding="utf-8") as f:
    f.write(md)
print(md)