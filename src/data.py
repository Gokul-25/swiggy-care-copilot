import pandas as pd


def read_orders(path):
    return pd.read_csv(path)


def read_tickets(path):
    return pd.read_csv(path)


def audit_orders(df):
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def clean_orders(df):
    df = df.drop_duplicates(keep="first").copy()
    df["order_date"] = pd.to_datetime(df["order_date"], format="%d-%m-%Y")
    df["restaurant_rating"] = df["restaurant_rating"].fillna(df["restaurant_rating"].median())
    df["customer_age"] = df["customer_age"].fillna(df["customer_age"].median())
    q1, q3 = df["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    df["is_high_value_order"] = (df["order_value_inr"] < q1 - 1.5 * iqr) | (
        df["order_value_inr"] > q3 + 1.5 * iqr
    )
    return df.reset_index(drop=True)


if __name__ == "__main__":
    raw = read_orders("data/raw/orders.csv")
    a = audit_orders(raw)
    print("Shape:", a["shape"], "| Duplicates:", a["duplicates"])
    print(a["dtypes"].to_markdown())
    print(a["missing"].to_markdown())
    print(a["describe"].round(2).to_markdown())
    clean = clean_orders(raw)
    print("Clean:", clean.shape, "| missing:", int(clean.isna().sum().sum()),
          "| unique order_id:", clean.order_id.is_unique,
          "| flagged high value:", int(clean.is_high_value_order.sum()))
    clean.to_csv("data/processed/orders_clean.csv", index=False)
    