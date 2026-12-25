"""Step 4. A model built like a real delivery.

minutes = kitchen time + route_km x minutes per km + small additions

Every kitchen, rider, day and hour gets its own multiplier. The multipliers are learned together,
and pulled towards "average" unless there is enough evidence, so rare riders do not get wild values.
"""
import numpy as np
import pandas as pd
import torch

from .data import codes

# Three clusters of restaurants (km east, km north) where evening orders take about 6 extra minutes.
HUBS, HUB_RADIUS, HUB_HOURS = [(-.8, 12.1), (.7, 15.6), (2.9, 20.0)], 1.3, (18, 22)
LOADS = ["kitchen_last_10", "kitchen_last_20", "kitchen_last_40", "building_last_10", "building_last_20", "kitchen_next_10"]
# How strongly each set of multipliers is pulled towards average.
PULL = dict(rider=3., rider_extra=3., building_kitchen=2., kitchen=3., drop=4., day_travel=2., day_kitchen=2.,
            travel_time=1., kitchen_time=1., rider_hour=10.)
SMOOTH_HOURS = 100.                           # neighbouring hours of one rider should be alike


def prepare(df, rider_ids):
    """Number the riders, places and times that get their own multiplier."""
    distance = np.min([np.hypot(df["restaurant_x"] - x, df["restaurant_y"] - y) for x, y in HUBS], axis=0)
    hour = df["hour"].values
    half = np.floor(hour * 2).astype(int) + 48 * (df["weekday"].values >= 5)
    index = {
        "rider": codes(rider_ids), "building_kitchen": df["building_kitchen"].values, "kitchen": df["kitchen"].values,
        "drop": codes(np.where(df["drop_orders"] >= 8, df["drop_id"].astype(str), "rare")),
        "day": df["day"].values, "fleet": codes(df["partner"] + df["vehicle"]), "partner": codes(df["partner"]),
        "half": half, "next_half": half // 48 * 48 + (half % 48 + 1) % 48,
        "hour": hour.astype(int), "next_hour": (hour.astype(int) + 1) % 24,
    }
    number = {
        "half_part": hour * 2 % 1, "hour_part": hour % 1, "route": df["route_km"].values,
        "items": (df["items_count"].values - 2.3) * .1,
        "hub": (distance < HUB_RADIUS) & (hour >= HUB_HOURS[0]) & (hour < HUB_HOURS[1]),
    }
    load = np.minimum(df[LOADS].values, 8)
    return index, number, load


def fit(inputs, y, rows, epochs, seed=0, fast=None, rider_hours=False):
    """Learn from `rows` and return (minutes, kitchen part, travel part) for every order."""
    index, number, load = inputs
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    i = {k: torch.tensor(np.asarray(v), dtype=torch.long) for k, v in index.items()}
    x = {k: torch.tensor(np.asarray(v, dtype=np.float32)) for k, v in number.items()}
    x["fast"] = torch.tensor(np.zeros(len(y)) if fast is None else fast, dtype=torch.float32)
    load, target = torch.tensor(load.astype(np.float32)), torch.tensor(np.nan_to_num(y), dtype=torch.float32)
    size = {k: int(v.max()) + 1 for k, v in i.items()}
    riders = size["rider"]
    shapes = dict(rider=riders, rider_extra=riders, building_kitchen=size["building_kitchen"], kitchen=size["kitchen"],
                  drop=size["drop"], day_travel=120, day_kitchen=120, travel_time=96, kitchen_time=96,
                  fleet=size["fleet"], partner=3, items=1, load=len(LOADS), rider_hour=riders * 24, fast=1, hub=1)
    w = {k: torch.zeros(s, requires_grad=True) for k, s in shapes.items()}
    w["base"] = torch.tensor([12., 3., 1.], requires_grad=True)

    def predict(r):
        # Kitchens switch between calm and rush at exact times, so each half hour has its own value.
        kitchen = (w["building_kitchen"][i["building_kitchen"][r]] + w["kitchen"][i["kitchen"][r]]
                   + w["kitchen_time"][i["half"][r]] + w["items"] * x["items"][r]
                   + (load[r] * w["load"]).sum(1) * .1 + w["day_kitchen"][i["day"][r]])
        # Traffic rises and falls smoothly, so we blend neighbouring half hours.
        part = x["half_part"][r]
        travel = (w["rider"][i["rider"][r]] + w["fleet"][i["fleet"][r]] + w["day_travel"][i["day"][r]]
                  + w["travel_time"][i["half"][r]] * (1 - part) + w["travel_time"][i["next_half"][r]] * part)
        if fast is not None:
            travel = travel + w["fast"] * x["fast"][r]
        if rider_hours:
            part, first = x["hour_part"][r], i["rider"][r] * 24
            travel = (travel + w["rider_hour"][first + i["hour"][r]] * (1 - part)
                      + w["rider_hour"][first + i["next_hour"][r]] * part)
        kitchen = w["base"][0] * torch.exp(kitchen)
        travel = w["base"][1] * torch.exp(travel) * x["route"][r]
        extra = (w["base"][2] + w["partner"][i["partner"][r]] * 10 + w["drop"][i["drop"][r]] * 5
                 + w["rider_extra"][i["rider"][r]] * 5 + w["hub"] * 5 * x["hub"][r])
        return kitchen + travel + extra, kitchen, travel

    pulled = {k: v for k, v in PULL.items() if k != "rider_hour" or rider_hours}
    rows = torch.tensor(rows)
    optimiser = torch.optim.Adam(w.values(), lr=.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, .05, total_steps=epochs * (len(rows) // 1024 + 1))
    for _ in range(epochs):
        for r in rows[torch.randperm(len(rows))].split(1024):
            p = predict(r)[0]
            # Long deliveries are naturally less exact, so their misses count a little less.
            loss = ((p - target[r]) ** 2 * 25 / (12 + .012 * p.detach() ** 2)).mean()
            loss = loss + sum(v * (w[k] ** 2).sum() for k, v in pulled.items()) * 10 / len(rows)
            if rider_hours:
                h = w["rider_hour"].view(riders, 24)
                loss = loss + SMOOTH_HOURS * ((h - h.roll(1, 1)) ** 2).sum() * 10 / len(rows)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    with torch.no_grad():
        return [v.numpy() for v in predict(torch.arange(len(y)))]


def fast_window(inputs, y, rows, minutes, travel, hour, effect=-.17):
    """Each rider is about 17% quicker for 5 hours, starting 1.75 h into the busy shift.

    For every possible start time, combine two clues: when the rider takes most orders, and when the
    training orders were quicker than expected. Returns the chance that each order falls in the window.
    """
    usual = np.histogram(hour, np.arange(0, 24.01, .25))[0].astype(float)
    usual /= usual.sum()
    starts = np.arange(0, 24, .25)
    middle = starts + .125
    busy = np.array([np.where(((middle - (s - 1.75)) % 24) < 8.5, 2.6, 1.) for s in starts])
    inside = (((middle[None] - starts[:, None]) % 24) < 5).astype(float)
    bins = np.floor(hour * 4).astype(int)
    known = np.zeros(len(y), bool)
    known[rows] = True
    miss, weight = np.clip(y - minutes, -20, 20), 1 / (12 + .012 * minutes ** 2)
    chance, start = np.zeros(len(y)), np.zeros(len(y))
    for orders in pd.Series(inputs[0]["rider"]).groupby(inputs[0]["rider"]).indices.values():
        clue = np.log(busy) @ np.bincount(bins[orders], minlength=96) - len(orders) * np.log((busy * usual).sum(1))
        j = orders[known[orders]]
        spread = max(1., np.sum(weight[j] * miss[j] ** 2) / max(len(j), 1))
        u = np.bincount(bins[j], weight[j] * miss[j] * travel[j], 96)
        v = np.bincount(bins[j], weight[j] * travel[j] ** 2, 96)
        average = inside @ v / v.sum() if v.sum() else 0
        gain = (effect * (inside @ u) - effect * average * u.sum()
                - .5 * effect ** 2 * (inside @ v * (1 - 2 * average) + average ** 2 * v.sum())) / spread
        p = np.exp(clue + gain - (clue + gain).max())
        chance[orders] = (p / p.sum() @ inside)[bins[orders]]
        start[orders] = starts[np.argmax(p)]
    return chance, start


def fit_all(inputs, y, rows, hour, seed=0):
    """Fit once, find each rider's fast window, then fit again with it."""
    minutes, _, travel = fit(inputs, y, rows, 8, seed)
    fast, start = fast_window(inputs, y, rows, minutes, travel, hour)
    return np.c_[tuple(fit(inputs, y, rows, 20, seed, fast, True)) + (fast, start)]
