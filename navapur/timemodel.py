"""Step 4. A model built like a real delivery.

minutes = pickup time + route_km x minutes per km + small additions

Every kitchen, rider, day and hour gets its own multiplier. The multipliers are learned together,
and pulled towards "average" unless there is enough evidence, so rare riders do not get wild values.
"""
import numpy as np
import pandas as pd
import torch

from . import shifts
from .data import codes

# Three clusters of restaurants (km east, km north) where evening orders take about 6 extra minutes.
HUBS, HUB_RADIUS, HUB_HOURS = [(-.8, 12.1), (.7, 15.6), (2.9, 20.0)], 1.3, (18, 22)
LOADS = ["kitchen_last_10", "kitchen_last_20", "kitchen_last_40", "building_last_10", "building_last_20", "kitchen_next_10"]
# How strongly each set of multipliers is pulled towards average.
PULL = dict(rider=3., rider_extra=3., building_kitchen=2., kitchen=60., drop=8., day_travel=2., day_kitchen=2.,
            travel_time=1., kitchen_time=1., rider_hour=10., late=1., bridge_time=3.)
SMOOTH_HOURS = 500.                           # neighbouring hours of one rider should be alike
CITY_STEPS = [60, 90, 110, 130, 150, 180, 230]                    # orders in the whole city within 40 minutes
LATE_STEPS = [-60, -40, -30, -25, -20, -15, -10, -5, 0]           # minutes until the rider's last order is done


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
        "city": np.digitize(df["city_last_40"] + df["city_next_40"], CITY_STEPS),
    }
    number = {
        "half_part": hour * 2 % 1, "hour_part": hour % 1, "route": df["route_km"].values,
        "items": (df["items_count"].values - 2.3) * .1,
        "cash": df["cash"], "bridge": df["crosses_river"],
        "hub": (distance < HUB_RADIUS) & (hour >= HUB_HOURS[0]) & (hour < HUB_HOURS[1]),
    }
    load = np.minimum(df[LOADS].values, 8)
    return index, number, load


def soft_max(a, b, softness):
    """The later of two times, with a rounded corner."""
    return b + softness * torch.nn.functional.softplus((a - b) / softness)


def fit(inputs, y, rows, epochs, seed=0, shift=None, rider=None):
    """Learn from `rows` and return (minutes, pickup part, travel part) for every order.

    shift: chance of the quick part, start and chance of a first order, from shifts.shifts
    rider: dict(gap=minutes since the rider's last order was done, weight=how much each order counts). It
           switches on the finest details. The result then also has the same three numbers for an unknown,
           average rider, which help to work out who delivered what.
    """
    index, number, load = inputs
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    as_float = lambda v: torch.tensor(np.asarray(v, dtype=np.float32))
    i = {k: torch.tensor(np.asarray(v), dtype=torch.long) for k, v in index.items()}
    x = {k: as_float(v) for k, v in number.items()}
    load, target = as_float(load), as_float(np.nan_to_num(y))
    if shift is not None:
        x["fast"], x["first"] = as_float(shift[:, 0]), as_float(shift[:, 2])
    if rider is not None:
        i["late"], weight = torch.tensor(np.digitize(rider["gap"], LATE_STEPS)), as_float(rider["weight"])
        busy = i["late"] < len(LATE_STEPS)
    size = {k: int(v.max()) + 1 for k, v in i.items()}
    riders = size["rider"]
    shapes = dict(rider=riders, rider_extra=riders, building_kitchen=size["building_kitchen"], kitchen=size["kitchen"],
                  drop=size["drop"], day_travel=120, day_kitchen=120, travel_time=96, kitchen_time=96,
                  fleet=size["fleet"], partner=3, items=1, load=len(LOADS), rider_hour=riders * 24, fast=1, hub=1, cash=1,
                  first_level=1, first_soft=1, first_extra=1, first_slope=1, late=10, late_soft=1,
                  city_kitchen=8, city_travel=8, bridge=1, bridge_time=48)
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
        if shift is not None:
            travel = travel + w["fast"] * x["fast"][r]
        if rider is not None:
            part, own = x["hour_part"][r], i["rider"][r] * 24
            travel = (travel + w["rider_hour"][own + i["hour"][r]] * (1 - part)
                      + w["rider_hour"][own + i["next_hour"][r]] * part)
        kitchen = w["base"][0] * torch.exp(kitchen)
        travel = w["base"][1] * torch.exp(travel) * x["route"][r]
        extra = (w["base"][2] + w["partner"][i["partner"][r]] * 10 + w["drop"][i["drop"][r]] * 5
                 + w["rider_extra"][i["rider"][r]] * 5 + w["hub"] * 5 * x["hub"][r] + w["cash"] * 5 * x["cash"][r])
        # Pickup happens when both the food and the rider are there, so the later of the two counts.
        if shift is not None:
            first = x["first"][r]
            ready = soft_max(15 + 10 * w["first_level"], kitchen, 2 * torch.exp(w["first_soft"]))
            if rider is not None:
                ready = ready + w["first_extra"] * 5 + w["first_slope"] * (kitchen - 15) * .5
            kitchen = kitchen + first * (ready - kitchen)
        if rider is not None:
            ready = soft_max(8 + 10 * w["late"][i["late"][r]], kitchen, 2 * torch.exp(w["late_soft"]))
            kitchen = kitchen + (1 - first) * busy[r] * (ready - kitchen)
            kitchen = kitchen + 3 * w["city_kitchen"][i["city"][r]]
            travel = travel * (1 + w["city_travel"][i["city"][r]])
            extra = extra + x["bridge"][r] * 5 * (w["bridge"] + w["bridge_time"][i["half"][r] // 2])
        return kitchen + travel + extra, kitchen, travel

    skip = set() if rider is not None else {"rider_hour", "late", "bridge_time"}
    pulled = {k: v for k, v in PULL.items() if k not in skip}
    rows = torch.tensor(rows)
    optimiser = torch.optim.Adam(w.values(), lr=.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, .05, total_steps=epochs * (len(rows) // 1024 + 1))
    for _ in range(epochs):
        for r in rows[torch.randperm(len(rows))].split(1024):
            p = predict(r)[0]
            # Long deliveries and erratic riders are naturally less exact, so their misses count less.
            importance = 25 / (12 + .012 * p.detach() ** 2) if rider is None else weight[r]
            loss = ((p - target[r]) ** 2 * importance).mean()
            loss = loss + sum(v * (w[k] ** 2).sum() for k, v in pulled.items()) * 10 / len(rows)
            if rider is not None:
                h = w["rider_hour"].view(riders, 24)
                loss = loss + SMOOTH_HOURS * ((h - h.roll(1, 1)) ** 2).sum() * 10 / len(rows)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    everyone = torch.arange(len(y))
    with torch.no_grad():
        result = [v.numpy() for v in predict(everyone)]
        if rider is not None:                 # the same orders with an average rider in the middle of a shift
            for k in ("rider", "rider_extra", "fast"):
                w[k].zero_()
            x["first"].zero_()
            result += [v.numpy() for v in predict(everyone)]
        return result


def minutes_free(df, riders, minutes):
    """Minutes between the end of the rider's previous order and this one. Below 0: still on the way."""
    s = pd.DataFrame({"rider": np.asarray(riders), "minute": df["minute"].values, "takes": minutes})
    s = s.sort_values(["rider", "minute"], kind="stable")
    g = s.groupby("rider")
    return (s["minute"] - g["minute"].shift() - g["takes"].shift()).fillna(9999).sort_index().values


def fit_all(df, riders, y, rows, shape, seed=0):
    """Fit three times, each time with more detail about the rider's day."""
    inputs = prepare(df, riders)
    stage = fit(inputs, y, rows, 10)
    shift = shifts.shifts(df, riders, stage, y, rows, shape)
    minutes, kitchen, travel = fit(inputs, y, rows, 10, 0, shift)
    # Riders whose times jump around at random should not teach the model much.
    squares = (y - minutes)[rows] ** 2 / shifts.noise(kitchen, travel)[rows]
    owner = np.asarray(riders)
    g = pd.Series(np.minimum(squares, 60)).groupby(owner[rows])
    jumpy = pd.Series(owner).map((g.sum() + 36) / (g.size() + 30)).fillna(1.5).values
    weight = 25 / ((12 + .012 * minutes ** 2) * np.maximum(jumpy, 1))
    rider = dict(gap=minutes_free(df, riders, minutes), weight=weight)
    out = fit(inputs, y, rows, 20, seed, shift, rider)
    return {"stage": np.c_[out[0], out[1], out[2], shift], "rest": out[3] - out[5], "travel": out[5], "minutes": out[0].astype(float)}
