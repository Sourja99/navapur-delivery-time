"""Charts that show the evidence behind each discovery."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import river
from .data import KM_PER_LAT, SOUTH

BLUE, ORANGE, AQUA, INK, SOFT, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True,
                     "grid.color": GRID, "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.titlelocation": "left", "axes.titlesize": 12,
                     "figure.dpi": 110, "legend.frameon": False})


def river_map(r):
    d, y, shape = r["df"].iloc[:r["n"]], r["y"][:r["n"]], r["river"]
    expected = np.polyval(np.polyfit(d["straight_km"], y, 1), d["straight_km"])
    pairs = d.assign(late=y - expected).groupby(["restaurant_id", "drop_id"]).agg(
        late=("late", "mean"), n=("late", "size"), a=("restaurant_x", "first"), b=("restaurant_y", "first"),
        c=("drop_x", "first"), d=("drop_y", "first")).query("n >= 5 and late > 20")
    fig, ax = plt.subplots(figsize=(6.5, 7))
    ax.plot(pairs[["a", "c"]].T.values, pairs[["b", "d"]].T.values, color=ORANGE, lw=.6, alpha=.5)
    ax.plot([], [], color=ORANGE, label="routes over 20 min later than distance suggests")
    ax.plot(shape[:river.POINTS], river.RIVER_Y, color=BLUE, lw=3, label="river found by the model")
    by = shape[river.POINTS:]
    ax.scatter(np.interp(by, river.RIVER_Y, shape[:river.POINTS]), by, s=80, color=INK, edgecolor="white", lw=2, zorder=5, label="bridges found by the model")
    ax.set(title="Late routes cross one hidden line", xlabel="km east", ylabel="km north", aspect="equal")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.08))
    return fig


def rush_hours(r):
    d = r["df"].iloc[:r["n"]]
    kitchen = pd.Series(r["first"]["pattern"][:r["n"], 1]).groupby(np.floor(d["hour"].values * 2) / 2).mean()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.stairs(kitchen.values, np.arange(0, 24.5, .5), color=BLUE, lw=2, baseline=None)
    ax.set(title="Kitchens slow down at exact times: 12:00 to 14:30 and 19:00 to 22:00", xlabel="hour the order was placed",
           ylabel="average kitchen minutes", ylim=(0, 18), xlim=(0, 24), xticks=range(0, 25, 2))
    return fig


def rating_waves(r):
    d = r["df"][r["df"]["partner"] == "C"].assign(rider=r["riders"]["pattern"])
    waves = d.groupby(["week", "rider"])["rider_rating"].first().unstack()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(waves.index, waves - waves.mean(), color=BLUE, lw=2, alpha=.6)
    ax.set(title=f"All {waves.shape[1]} partner C riders: ratings rise and fall in the same nine-week wave", xlabel="week", xticks=range(0, 18, 2),
           ylabel="rating minus the rider's average")
    return fig


def early_riders(r):
    n = r["n"]
    ratio = pd.DataFrame({"rider": r["riders"]["pattern"][:n].values, "travel": r["first"]["pattern"][:n, 2],
                          "miss": r["y"][:n] - r["first"]["pattern"][:n, 0]})
    size = ratio.groupby("rider")["miss"].agg(["std", "size"])
    odd = size[(size["size"] > 350) & (size["std"] > 8)].index
    ratio = ratio[ratio["travel"] > 12]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bins = np.arange(-1.2, 1.81, .1)
    for rows, colour, label in ((~ratio["rider"].isin(odd), BLUE, "most riders"),
                                (ratio["rider"].isin(odd), ORANGE, f"{len(odd)} unusual rider profiles")):
        share = np.histogram(ratio["miss"][rows] / ratio["travel"][rows], bins)[0] / rows.sum() * 100
        ax.stairs(share, bins, color=colour, lw=2, label=label)
    ax.set(title="A few riders have two kinds of trip: marked delivered early, or not",
           xlabel="minutes later than expected, divided by expected travel minutes", ylabel="% of orders")
    ax.legend()
    return fig


def first_orders(r):
    n = r["n"]
    d = r["df"].assign(rider=r["riders"]["pattern"]).sort_values(["rider", "minute"])
    d["idle"] = d.groupby("rider")["minute"].diff()
    d = d.sort_index().iloc[:n].assign(miss=r["y"][:n] - r["first"]["pattern"][:n, 0], kitchen_part=r["first"]["pattern"][:n, 1])
    d = d[d["rider"].map(d.groupby("rider")["miss"].std()) < 7]
    edges, names = [0, 8, 10, 15, 20, 90], ["under 8", "8 to 10", "10 to 15", "15 to 20", "over 20"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for shift, rows, colour, label in ((-.19, d["idle"] > 1200, ORANGE, "first order after 20+ hours off"),
                                       (.19, d["idle"].between(20, 120), BLUE, "20 to 120 minutes after the last order")):
        mean = d[rows].groupby(pd.cut(d["kitchen_part"], edges))["miss"].mean()
        ax.bar(np.arange(5) + shift, mean, .34, color=colour, label=label)
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.set(title="After a day off, quick kitchens end up waiting for the rider", xlabel="expected kitchen minutes",
           ylabel="minutes later than expected", xticks=range(5), xticklabels=names)
    ax.grid(axis="x", visible=False)
    ax.legend()
    return fig


ALL = dict(river=river_map, rush_hours=rush_hours, rating_waves=rating_waves, early_riders=early_riders, first_orders=first_orders)


def save_all(result, folder="charts"):
    os.makedirs(folder, exist_ok=True)
    for name, draw in ALL.items():
        fig = draw(result)
        fig.savefig(f"{folder}/{name}.png", bbox_inches="tight")
        plt.close(fig)
