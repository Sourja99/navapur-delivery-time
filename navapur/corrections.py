"""Step 7. LightGBM learns what the delivery-like model still gets wrong.

Most of the new information is about the rider's day: where the rider was before this order, how long
they had been waiting, and how soon the next order came.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import codes
from .river import route_km
from .shifts import noise

SETTINGS = dict(objective="l2", learning_rate=.03, num_leaves=31, min_child_samples=80, feature_fraction=.5,
                bagging_fraction=.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=1, deterministic=True,
                force_row_wise=True)
ROUNDS = 500


def rider_day_features(df, riders, stage, shape):
    """`stage` holds the first model's minutes, pickup part, travel part, and what we know about the shift."""
    f = pd.DataFrame(stage, columns=["minutes", "kitchen_part", "travel_part", "fast", "fast_start", "first_of_shift"])
    s = df[["minute", "day", "restaurant_x", "restaurant_y", "drop_x", "drop_y", "restaurant_id"]].assign(
        rider=riders.values, minutes=f["minutes"]).sort_values(["rider", "minute"], kind="stable")
    g = s.groupby("rider")
    before, after = g.shift(1), g.shift(-1)
    out = pd.DataFrame(index=s.index)
    out["since_previous"] = s["minute"] - before["minute"]
    out["until_next"] = after["minute"] - s["minute"]
    out["since_second_previous"] = s["minute"] - g["minute"].shift(2)
    out["from_previous_drop"] = np.hypot(s["restaurant_x"] - before["drop_x"], s["restaurant_y"] - before["drop_y"])
    out["to_next_restaurant"] = np.hypot(after["restaurant_x"] - s["drop_x"], after["restaurant_y"] - s["drop_y"])
    out["from_second_previous_drop"] = np.hypot(s["restaurant_x"] - g["drop_x"].shift(2), s["restaurant_y"] - g["drop_y"].shift(2))
    for name, a, b in (("route_from_previous", (before["drop_x"], before["drop_y"]), (s["restaurant_x"], s["restaurant_y"])),
                       ("route_to_next", (s["drop_x"], s["drop_y"]), (after["restaurant_x"], after["restaurant_y"]))):
        km = route_km(shape, *(v.values for v in a + b))
        out[name] = np.where(np.isnan(a[0].values + b[0].values), np.nan, km)
    out["idle"] = out["since_previous"] - before["minutes"]                 # below 0: still on the last order
    out["next_after_finish"] = out["until_next"] - s["minutes"]
    out["order_of_day"] = s.groupby(["rider", "day"]).cumcount()
    session = (~(out["since_previous"] < 480)).cumsum()                     # a new session after 8 h without orders
    out["order_of_session"] = s.groupby(session).cumcount()
    out["session_minutes"] = s["minute"] - s.groupby(session)["minute"].transform("first")
    first = s[out["order_of_day"] == 0].groupby("rider")[["restaurant_x", "restaurant_y"]].median()
    out["from_home"] = route_km(shape, s["rider"].map(first["restaurant_x"]).values, s["rider"].map(first["restaurant_y"]).values,
                                s["restaurant_x"].values, s["restaurant_y"].values)
    centre = g[["restaurant_x", "restaurant_y"]].median()
    out["from_centre"] = np.hypot(s["restaurant_x"] - s["rider"].map(centre["restaurant_x"]), s["restaurant_y"] - s["rider"].map(centre["restaurant_y"]))
    out["same_restaurant"] = (before["restaurant_id"] == s["restaurant_id"]) * 1.
    out["rider_orders"] = g["minute"].transform("size")
    f = f.join(out)
    f["into_fast"] = (df["hour"] - f["fast_start"]) % 24
    f["pace"] = f["travel_part"] / np.maximum(df["route_km"], .3)
    columns = ["hour", "weekday", "day", "route_km", "straight_km", "detour_km", "crosses_river", "restaurant_x", "restaurant_y",
               "drop_x", "drop_y", "items_count", "order_value", "restaurant_rating", "rider_rating", "rider_age",
               "kitchen_last_5", "kitchen_last_10", "kitchen_last_20", "kitchen_next_10", "building_last_10", "building_last_20",
               "restaurant_orders", "drop_orders", "cuisines_here", "cash", "city_last_20", "city_last_40", "city_last_90",
               "city_next_20", "city_next_40", "city_next_90"]
    f = f.join(df[columns])
    for c in ("cuisine", "vehicle", "partner"):
        f[c] = codes(df[c])
    return f.drop(columns="fast_start")


def add_past_misses(f, df, riders, y, rows):
    """How reliable each rider is, and how their other training orders within 10 hours went."""
    f = f.copy()
    miss = pd.Series(np.nan, index=df.index)
    miss.iloc[rows] = y[rows] - f["minutes"].values[rows]
    f["rider_spread"] = riders.map(miss.groupby(riders).std()).fillna(5).astype(float)
    ratio = np.clip(miss.values / np.maximum(f["travel_part"].values, 6), -1, 1.5)
    minute, near, evidence = df["minute"].values, np.zeros(len(df)), np.zeros(len(df))
    for orders in riders.groupby(riders).indices.values():
        orders = orders[np.argsort(minute[orders], kind="stable")]
        t, r = minute[orders], ratio[orders]
        ok = np.isfinite(r)
        lo, hi = np.searchsorted(t, t - 600), np.searchsorted(t, t + 600)
        for a in range(len(orders)):
            j = np.arange(lo[a], hi[a])
            j = j[(j != a) & ok[j]]                                          # never the order itself
            if len(j):
                w = np.exp(-np.abs(t[j] - t[a]) / 150)
                near[orders[a]], evidence[orders[a]] = (w * r[j]).sum() / (w.sum() + 1), w.sum()
    f["recent_miss"], f["recent_evidence"] = near, evidence
    return f


def add_comparison(x, everyone):
    """Compare this rider split with the other splits. Where they disagree, the rider is uncertain."""
    column = lambda c: np.stack([o[c].values for o in everyone], 1)
    minutes, x = column("minutes"), x.copy()
    x["others_minutes"] = minutes.mean(1) - x["minutes"]
    x["others_spread"] = minutes.std(1)
    x["others_travel"] = column("travel_part").mean(1) - x["travel_part"]
    x["others_first"] = column("first_of_shift").mean(1)
    return x


def correct(x, y, fit_rows, predict_rows, seed=1):
    """Learn the misses of the first model. Orders that are naturally less exact count less."""
    spread = np.maximum(x["rider_spread"].values / 4.2, 1)
    weight = 1 / (np.sqrt(noise(x["kitchen_part"].values, x["travel_part"].values)) * spread)
    weight = weight[fit_rows] / weight[fit_rows].mean()
    target = y[fit_rows] - x["minutes"].values[fit_rows]
    model = lgb.train(dict(SETTINGS, seed=seed), lgb.Dataset(x.iloc[fit_rows], target, weight=weight), ROUNDS)
    return x["minutes"].values[predict_rows] + model.predict(x.iloc[predict_rows]), model


def steady_erratic(final, y, kitchen, travel, riders, fit_rows, rest):
    """About nine riders jump at random between very quick and very slow deliveries.

    For them the detailed model reads meaning into luck. A plain rule (pickup + 4.5 + 1.05 x travel) is steadier,
    so we mix it in. The share of the rule, at most 70%, is chosen for each rider on the fitting rows only.
    """
    riders = np.asarray(riders)
    rule, out = kitchen + 4.5 + 1.05 * travel, final[rest].copy()
    for rider, k in pd.Series(fit_rows).groupby(riders[fit_rows]).indices.items():
        i = fit_rows[k]
        miss = y[i] - final[i]
        if len(i) < 200 or np.sqrt(np.mean(miss ** 2)) < 6:
            continue
        change = rule[i] - final[i]
        share = np.clip((change * miss).sum() / (change ** 2).sum(), 0, .7)
        mine = riders[rest] == rider
        out[mine] += share * (rule[rest][mine] - final[rest][mine])
    return out
