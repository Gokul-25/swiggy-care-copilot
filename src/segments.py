import sys
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def customer_table(orders):
    return orders.groupby("customer_id", as_index=False)[FEATURES].first()


def scan_k(cust):
    X = StandardScaler().fit_transform(cust[FEATURES])
    rows = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        rows.append([k, round(km.inertia_, 2), round(silhouette_score(X, km.labels_), 4)])
    return pd.DataFrame(rows, columns=["K", "inertia", "silhouette"])


def fit_segments(orders, k):
    cust = customer_table(orders)
    scaler = StandardScaler().fit(cust[FEATURES])
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaler.transform(cust[FEATURES]))
    cust["segment"] = km.labels_
    cust[["customer_id", "segment"]].to_csv("data/processed/customer_segments.csv", index=False)
    joblib.dump({"scaler": scaler, "kmeans": km}, "models/segmenter.pkl")
    model_df = orders.merge(cust[["customer_id", "segment"]], on="customer_id", how="left")
    model_df.to_csv("data/processed/orders_model.csv", index=False)
    prof = cust.groupby("segment").agg(
        customers=("customer_id", "count"),
        orders_last_90d=("orders_last_90d", "mean"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        customer_tenure_days=("customer_tenure_days", "mean"),
    )
    prof["refund_rate_pct"] = model_df.groupby("segment")["refund_requested"].mean() * 100
    return prof.round(2)


if __name__ == "__main__":
    orders = pd.read_csv("data/processed/orders_features.csv")
    mode = sys.argv[1] if len(sys.argv) > 1 else "scan"
    if mode == "scan":
        cust = customer_table(orders)
        print("Customers:", len(cust))
        print(scan_k(cust).to_markdown(index=False))
    elif mode == "fit":
        k = int(sys.argv[2])
        print(fit_segments(orders, k).to_markdown())