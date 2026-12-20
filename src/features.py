import pandas as pd

MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}
DISTANCE_BINS = [0, 2, 4, 6, 10, 15]
DISTANCE_LABELS = ["0-2km", "2-4km", "4-6km", "6-10km", "10km+"]
ONE_HOT_COLS = ["city_tier", "cuisine_category", "payment_mode", "weather"]


def build_features(df):
    df = df.copy()
    df["order_date"] = pd.to_datetime(df["order_date"])

    # date-time features
    df["order_month"] = df["order_date"].dt.month
    df["order_dayofweek"] = df["order_date"].dt.day_of_week
    df["is_weekend"] = (df["order_dayofweek"] >= 5).astype(int)

    # derived features
    df["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    df["delay_ratio"] = df["delay_min"] / df["promised_eta_min"]
    df["value_per_item"] = df["order_value_inr"] / df["items_count"]

    # binned distance
    df["distance_band"] = pd.cut(
        df["delivery_distance_km"], bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS, include_lowest=True,
    )

    # ordinal encoding: Basic < Silver < Gold
    df["membership_level_code"] = df["membership_level"].map(MEMBERSHIP_ORDER)

    # one-hot encoding (originals are kept, dummies are added)
    dummies = pd.get_dummies(df[ONE_HOT_COLS], prefix=ONE_HOT_COLS, dtype=int)
    df = pd.concat([df, dummies], axis=1)
    return df


if __name__ == "__main__":
    clean = pd.read_csv("data/processed/orders_clean.csv")
    feats = build_features(clean)
    feats.to_csv("data/processed/orders_features.csv", index=False)
    print("Shape:", feats.shape)
    print("Missing values:", int(feats.isna().sum().sum()))
    print("distance_band missing:", int(feats["distance_band"].isna().sum()))
    print(feats["distance_band"].value_counts().sort_index().to_markdown())
    print(feats["membership_level_code"].value_counts().sort_index().to_markdown())
    print(list(feats.columns))
