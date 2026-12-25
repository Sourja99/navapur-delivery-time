"""Step 2. Find the hidden river and its three bridges from the delays, then measure real routes."""
import numpy as np
from numba import njit, prange

HEIGHT, POINTS = 28.86, 24                    # map height in km, points along the river
RIVER_Y = np.linspace(0, HEIGHT, POINTS)
# Rough first guess, read off a map of slow training trips: river (km east) from south to north, then bridges (km north).
FIRST_GUESS = np.r_[np.interp(RIVER_Y, np.linspace(0, HEIGHT, 12),
                              [5.3, 6.4, 5.3, 3.2, 3.2, 3.7, 6.4, 6.4, 6.4, 4.3, 4.3, 4.3]), 5.6, 15.0, 23.3]


def crosses(shape, ax, ay, bx, by):
    line = shape[:POINTS]
    return (ax > np.interp(ay, RIVER_Y, line)) != (bx > np.interp(by, RIVER_Y, line))


def route_km(shape, ax, ay, bx, by):
    """Distance from a to b. Trips that cross the river must use the nearest bridge."""
    line, bridge_y = shape[:POINTS], shape[POINTS:]
    bridge_x = np.interp(bridge_y, RIVER_Y, line)
    via = np.min([np.hypot(ax - x, ay - y) + np.hypot(bx - x, by - y) for x, y in zip(bridge_x, bridge_y)], axis=0)
    return np.where(crosses(shape, ax, ay, bx, by), via, np.hypot(ax - bx, ay - by))


@njit(parallel=True)
def _loss(shape, points, ax, ay, bx, by, rest, pace, weight):
    """Total misfit of single orders when every route is measured with this river."""
    step = HEIGHT / (points - 1)
    bridge_x = np.empty(len(shape) - points)
    for b in range(len(bridge_x)):
        i = min(max(int(shape[points + b] / step), 0), points - 2)
        t = shape[points + b] / step - i
        bridge_x[b] = shape[i] * (1 - t) + shape[i + 1] * t
    total = 0.
    for k in prange(len(ax)):
        side = 0
        for x, y in ((ax[k], ay[k]), (bx[k], by[k])):
            place = min(max(y / step, 0.), points - 1.)
            i = min(int(place), points - 2)
            side += x > shape[i] * (1 - place + i) + shape[i + 1] * (place - i)
        km = np.hypot(ax[k] - bx[k], ay[k] - by[k])
        if side == 1:
            km = 1e9
            for b in range(len(bridge_x)):
                x, y = bridge_x[b], shape[points + b]
                km = min(km, np.hypot(ax[k] - x, ay[k] - y) + np.hypot(bx[k] - x, by[k] - y))
        miss = abs(rest[k] - pace[k] * km) * weight[k]
        total += miss * miss if miss < 2 else 4 * miss - 4                # very late orders count less
    return total


def improve_river(df, y, rows, shape, minutes, travel):
    """Move the river to where it best explains single orders, given a model of kitchens and traffic.

    Keep everything else fixed and change only the route length. Slide each pair of neighbouring river
    points (or bridges) over a grid of positions, keep the best, and repeat with smaller moves.
    """
    x = df[["restaurant_x", "drop_x"]].values[rows]
    k = rows[(x.min(1) < 9) & (x.max(1) > 1.5)]                           # orders with an end near the river
    ends = [df[c].values[k] for c in ("restaurant_x", "restaurant_y", "drop_x", "drop_y")]
    pace = (travel / np.maximum(df["route_km"].values, 1e-6))[k].astype(float)
    rest, weight = (y - minutes + travel)[k], 1 / np.sqrt(12 + .012 * minutes[k].astype(float) ** 2)
    loss = lambda s: _loss(s, POINTS, *ends, rest, pace, weight)
    best, score = shape.copy(), loss(shape)
    for reach in (1.5, .8, .4, .4, .15):
        moves = np.linspace(-reach, reach, 13)
        for i in range(len(best) - 1):
            centre = best.copy()
            for a in moves:
                for b in moves:
                    trial = centre.copy()
                    trial[i] += a
                    trial[i + 1] += b
                    new = loss(trial)
                    if new < score:
                        best, score = trial, new
    return best


def add_routes(df, shape):
    ends = [df[c].values for c in ("restaurant_x", "restaurant_y", "drop_x", "drop_y")]
    df["route_km"] = route_km(shape, *ends)
    df["detour_km"] = df["route_km"] - df["straight_km"]
    df["crosses_river"] = crosses(shape, *ends).astype(int)
