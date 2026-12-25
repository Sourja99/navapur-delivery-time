"""Step 5. When does each rider's shift start?

Riders start at about 6:40, 8:40, 10:45, 15:40 or 17:40 and take most orders in the hours after that.
Knowing the start matters twice:
  * a rider is about 14% quicker during the first 6.25 hours of the shift;
  * on the first order of a shift the pickup takes at least about 15 minutes, however fast the kitchen is.
"""
import numpy as np
import pandas as pd

QUARTERS = 96                                 # possible start times: every 15 minutes
FAST_QUARTERS = 25                            # the quick part of the shift
FAST, SLOW = -.092, .055                      # change in minutes per km inside and outside the quick part
FIRST_PICKUP = 15.5
# AFTER_START[s, q]: how many quarter hours after start s the clock quarter q comes
AFTER_START = (np.arange(QUARTERS)[None] - np.arange(QUARTERS)[:, None]) % QUARTERS


def noise(kitchen, travel):
    """Natural variance of a delivery time: long waits and long rides are less exact."""
    return 4.07 + .0143 * kitchen ** 2 + .0074 * travel ** 2


def clock_quarter(df):
    return np.floor(df["hour"].values * 4).astype(int)


def first_guess():
    """Orders per quarter hour after the start of the shift, relative to the average."""
    return np.where(np.arange(QUARTERS) < 34, 2.6, 1.)


def _scores(shape, usual):
    return np.log(shape)[AFTER_START], np.log((shape[AFTER_START] * usual).sum(1))


def find_shifts(df, riders, stage, y, rows, shape, prior=None):
    """Weigh every possible start for every rider using two clues: when the orders come, and how fast they were.

    `stage` = (minutes, kitchen, travel) from a model that knows nothing about shifts.
    Returns the chance of being in the quick part, the likeliest start (hour), the chance of being the first
    order of a shift, and each rider's chances for all 96 starts.
    """
    minutes, kitchen, travel = stage[:3]
    quarter, hours = clock_quarter(df), df["minute"].values / 60
    usual = np.bincount(quarter, minlength=QUARTERS) + 1.
    log_shape, norm = _scores(shape, usual / usual.mean())
    known = np.zeros(len(df), bool)
    known[rows] = True
    miss, weight = y - minutes, 1 / noise(kitchen, travel)
    known &= np.nan_to_num(np.abs(miss), nan=99) < 20
    prior = np.zeros(QUARTERS) if prior is None else np.log(prior)
    fast, start, first, chances = np.zeros(len(df)), np.zeros(len(df)), np.zeros(len(df)), {}
    for rider, i in pd.Series(np.asarray(riders)).groupby(np.asarray(riders)).indices.items():
        i = i[np.argsort(hours[i], kind="stable")]
        shift_day = np.floor((hours[i][None] - np.arange(QUARTERS)[:, None] / 4) / 24)
        opens = np.c_[np.ones(QUARTERS, bool), shift_day[:, 1:] != shift_day[:, :-1]]
        quick = AFTER_START[:, quarter[i]] < FAST_QUARTERS
        score = log_shape[:, quarter[i]].sum(1) - len(i) * norm + prior
        j = known[i]
        if j.sum() > 5:
            t, w = travel[i][j], weight[i][j]
            rest = (miss[i][j][None] - np.where(quick[:, j], FAST, SLOW) * t
                    - np.where(opens[:, j], np.maximum(FIRST_PICKUP - kitchen[i][j], 0), 0))
            rest = rest - ((w * t * rest).sum(1) / ((w * t * t).sum() + 3))[:, None] * t      # own usual speed
            spread = max(1, np.median((w * rest * rest).mean(1)))
            score = score - .45 * np.minimum(w * rest * rest / spread, 12).sum(1)
        p = np.exp(score - score.max())
        p /= p.sum()
        fast[i], first[i], start[i], chances[rider] = p @ quick, p @ opens, p.argmax() / 4, p
    return np.stack([fast, start, first], 1), chances


def shifts(df, riders, stage, y, rows, shape):
    """Riders share a few common start times, so a second pass uses how popular each start is."""
    _, chances = find_shifts(df, riders, stage, y, rows, shape)
    popular = np.sum(list(chances.values()), 0) + .15
    popular = popular + .25 * (np.roll(popular, 1) + np.roll(popular, -1))
    return find_shifts(df, riders, stage, y, rows, shape, popular / popular.sum())[0]


def learn_shape(df, riders, stage, y, rows, sure):
    """Learn how orders spread over a shift from riders whose identity is certain."""
    quarter, shape = clock_quarter(df), first_guess()
    usual = np.bincount(quarter, minlength=QUARTERS) + 1.
    usual /= usual.mean()
    orders = {u: i for u, i in riders.groupby(riders).indices.items() if u in sure}
    use = np.flatnonzero(riders.isin(list(sure)).values)
    for _ in range(8):
        start = find_shifts(df.iloc[use], riders.iloc[use], [s[use] for s in stage[:3]], y[use],
                            np.flatnonzero(np.isin(use, rows)), shape)[0][:, 1]
        begin = np.zeros(len(df))
        begin[use] = start * 4
        seen, expected = np.zeros(QUARTERS), np.zeros(QUARTERS)
        for i in orders.values():
            s = int(begin[i[0]])
            seen += np.bincount((quarter[i] - s) % QUARTERS, minlength=QUARTERS)
            turned = np.roll(usual, -s)
            expected += turned * len(i) / (turned * shape).sum()
        smooth = lambda v: .25 * np.roll(v, 1) + .5 * v + .25 * np.roll(v, -1)
        shape = smooth(seen) / smooth(expected)
        shape = np.maximum(shape / shape.mean(), .02)
    return shape
