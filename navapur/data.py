"""Step 1. Load the files and undo the differences between the three delivery partners."""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

# Everything on the map is measured in km east and north of this corner.
SOUTH, WEST = 16.39, 75.0
KM_PER_LAT, KM_PER_LON = 111.0, 106.7
START = pd.Timestamp("2026-10-01")

VEHICLES = {"motorcycle": "motorbike", "bike": "motorbike", "scooty": "scooter", "scooter": "scooter",
            "ev": "electric", "electric_scooter": "electric", "e-scooter": "electric",
            "bicycle": "bicycle", "cycle": "bicycle"}


def codes(values):
    """Turn labels into whole numbers 0, 1, 2, ..."""
    return pd.factorize(np.asarray(values))[0]


def orders_between(df, key, start, end):
    """For each order, count orders with the same key placed in [now - end, now - start) minutes."""
    minute = df["minute"].values
    out = np.zeros(len(df))
    for rows in df.groupby(key).indices.values():
        times = np.sort(minute[rows])
        out[rows] = (np.searchsorted(times, minute[rows] - start, "left")
                     - np.searchsorted(times, minute[rows] - end, "left"))
    return out


def load(train_path, test_path):
    """Return all orders in one table (training rows first) and the number of training rows."""
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    df = pd.concat([train, test], ignore_index=True)

    # Each partner writes the order time in its own way. Partner C uses UTC, 5 h 30 min behind India.
    text = df["order_time"]
    df["partner"] = np.where(text.str.endswith("Z"), "C", np.where(text.str[2] == "-", "B", "A"))
    time = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    for partner, style in {"A": "%Y-%m-%d %H:%M:%S", "B": "%d-%m-%Y %H:%M", "C": "%Y-%m-%dT%H:%M:%SZ"}.items():
        rows = df["partner"] == partner
        time[rows] = pd.to_datetime(text[rows], format=style)
    time = time + pd.to_timedelta(np.where(df["partner"] == "C", 330, 0), unit="min")
    df["minute"] = (time - START).dt.total_seconds() / 60
    df["hour"] = time.dt.hour + time.dt.minute / 60
    df["weekday"] = time.dt.dayofweek
    df["day"] = (time.dt.normalize() - START).dt.days
    df["week"] = df["day"] // 7
    df["vehicle"] = df["rider_vehicle"].str.lower().map(VEHICLES)

    # GPS points jitter by a few metres. Grouping close points recovers the real places.
    for place, radius in (("restaurant", 25), ("drop", 30)):
        metres = np.c_[df[f"{place}_lat"] * KM_PER_LAT * 1000, df[f"{place}_lon"] * KM_PER_LON * 1000]
        df[f"{place}_id"] = DBSCAN(eps=radius, min_samples=1).fit(metres).labels_
        middle = df.groupby(f"{place}_id")
        df[f"{place}_x"] = (middle[f"{place}_lon"].transform("median") - WEST) * KM_PER_LON
        df[f"{place}_y"] = (middle[f"{place}_lat"].transform("median") - SOUTH) * KM_PER_LAT
        df[f"{place}_orders"] = middle["id"].transform("size")
    df["straight_km"] = np.hypot(df["drop_x"] - df["restaurant_x"], df["drop_y"] - df["restaurant_y"])

    # One building can hold several kitchens. Cuisine, partner and rating tell them apart.
    df["building_kitchen"] = codes(df["restaurant_id"].astype(str) + df["cuisine"])
    df["kitchen"] = codes(df["building_kitchen"].astype(str) + df["partner"] + df["restaurant_rating"].astype(str))
    df["cuisines_here"] = df.groupby("restaurant_id")["cuisine"].transform("nunique")

    # How busy the kitchen and the building are around the order.
    for minutes in (5, 10, 20, 40):
        df[f"kitchen_last_{minutes}"] = orders_between(df, "building_kitchen", 0, minutes)
    for minutes in (10, 20):
        df[f"building_last_{minutes}"] = orders_between(df, "restaurant_id", 0, minutes)
    df["kitchen_next_10"] = orders_between(df, "building_kitchen", -10, 0)
    # How busy the whole city is, and whether the customer pays in cash at the door.
    times = np.sort(df["minute"].values)
    place = np.searchsorted(times, df["minute"].values)
    for minutes in (20, 40, 90):
        df[f"city_next_{minutes}"] = np.searchsorted(times, df["minute"].values + minutes) - place
        df[f"city_last_{minutes}"] = place - np.searchsorted(times, df["minute"].values - minutes)
    df["cash"] = df["payment_method"].str.upper().isin(["CASH", "COD", "CASH_ON_DELIVERY"]).astype(float)
    return df, len(train)
