"""Step 3a. How many riders are there, and what does each rider's rating look like week by week?

The files hide rider names. Orders with the same partner, vehicle and rider age form a group. Inside a
group, riders differ only by their rating, which rises and falls in a slow wave of about nine weeks.
No delivery times are used in this file.
"""
from multiprocessing import Pool

import numpy as np

WEEKS = np.arange(18)
WAVE = 0.06                                   # every rating moves up and down by this much
USUAL_RATE, RATE_SPREAD = 7.8, 2.6            # orders a rider delivers per day


def group_names(df):
    age = df["rider_age"].fillna(-1).astype(int).astype(str)
    return df["partner"] + "|" + df["rider_vehicle"] + "|" + age


def rating_period(df, group):
    """Length of the rating wave in weeks. Partner C shows two decimals, so its curves are clear."""
    c = df["partner"] == "C"
    curves = df[c].groupby([group[c], df["week"][c]])["rider_rating"].first().unstack().dropna().values.T

    def misfit(period):
        x = np.c_[np.ones(18), np.sin(2 * np.pi * WEEKS / period), np.cos(2 * np.pi * WEEKS / period)]
        return ((curves - x @ np.linalg.lstsq(x, curves, rcond=None)[0]) ** 2).mean()

    return min(np.arange(8, 10, .01), key=misfit)


def possible_patterns(period, step):
    """Every weekly run of rounded ratings a rider could show (rating x 10), and how common each one is."""
    found = {}
    for base in np.arange(3.3, 5.1, .01):
        for shift in np.arange(0, 2 * np.pi, 2 * np.pi / 40):
            rating = np.minimum(base + WAVE * np.sin(2 * np.pi * WEEKS / period + shift), 5.)
            shown = tuple(np.round(np.floor(np.round(rating / step, 6) + .5) * step * 10).astype(int))
            found[shown] = found.get(shown, 0) + 1
    share = np.array(list(found.values()), float)
    return np.array(list(found)), np.log(share / share.sum())


def fit_patterns(job):
    """Explain a group's weekly order counts with K riders, for several K, and keep the best K."""
    name, week, shown, days, patterns, common, sizes, trust = job
    counts = np.zeros((18, 52))
    np.add.at(counts, (week, shown), 1)
    used = np.unique(shown)
    keep = np.isin(patterns, used).all(1)
    patterns, common, counts = patterns[keep], common[keep], counts[:, used]
    shows = (patterns[:, :, None] == used) * days[None, :, None]             # pattern x week x rating
    noise = .03 * days[:, None]
    best = (-1e18, None)
    for k in sizes:
        for seed in range(24):
            rng = np.random.default_rng(seed)
            chosen, rate = list(rng.integers(0, len(patterns), k)), np.full(k, counts.sum() / 120 / k)
            for _ in range(15):
                before = list(chosen)
                for i in rng.permutation(k):
                    others = noise + sum(rate[j] * shows[chosen[j]] for j in range(k) if j != i)
                    expected = others[None] + rate[i] * shows
                    chosen[i] = int((trust * (counts * np.log(expected) - expected).sum((1, 2)) + common).argmax())
                for _ in range(8):
                    expected = noise + np.tensordot(rate, shows[chosen], 1)
                    rate = np.array([(counts * rate[j] * shows[chosen[j]] / expected).sum() for j in range(k)]) / 120
                    rate = np.maximum(rate, .05)
                    for p in set(chosen):                                    # look-alike riders share orders equally
                        same = [j for j in range(k) if chosen[j] == p]
                        rate[same] = rate[same].mean()
                if chosen == before:
                    break
            expected = noise + np.tensordot(rate, shows[chosen], 1)
            likely = np.where(rate > 3, -.5 * ((rate - USUAL_RATE) / RATE_SPREAD) ** 2, -2.5).sum()
            score = (trust * (counts * np.log(expected) - expected).sum() + likely + common[chosen].sum() - 1.5 * k)
            if score > best[0]:
                best = (score, patterns[chosen])
    return name, best[1]


def _as_pattern(text):
    """'8899...' means a rating of 4.0, 4.0, 4.5, 4.5, ... for partner B, which shows half stars."""
    return np.array([int(c) * 5 for c in text])


def adjust(found):
    """Three groups of partner B needed a different number of riders.

    Half stars hide most of the wave, so order counts alone cannot settle these groups. We tried other
    numbers of riders and kept the one that best predicted training orders left out of the test.
    """
    out = dict(found)
    out["B|Scooty|-1"] = np.r_[found["B|Scooty|-1"], [_as_pattern("889998888889998888"), np.full(18, 45)]]
    out["B|EV|23"], out["B|Bike|24"] = found["B|EV|23"][:2], found["B|Bike|24"][:3]
    return out


def find_patterns(df, trust=.5):
    """Return {group: one row of 18 weekly ratings per rider}."""
    group = group_names(df)
    period = rating_period(df, group)
    shown = np.round(df["rider_rating"].values * 10).astype(int)
    library = {"A": possible_patterns(period, .1), "B": possible_patterns(period, .5)}
    days = df.groupby("week")["day"].nunique().values
    jobs = []
    for name, rows in group.groupby(group).indices.items():
        if name[0] == "C":
            continue                          # partner C: one rider per group already
        low = max(1, int(df.iloc[rows].groupby("week")["rider_rating"].nunique().max()) - 1)
        high = max(low, int(np.ceil(len(rows) / 120 / 5.5))) + 1
        jobs.append((name, df["week"].values[rows], shown[rows], days, *library[name[0]], range(low, high + 1), trust))
    jobs.sort(key=lambda j: -len(j[1]))
    with Pool() as pool:
        return adjust(dict(pool.imap(fit_patterns, jobs, chunksize=1)))
