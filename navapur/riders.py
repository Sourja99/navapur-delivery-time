"""Step 3. Work out which rider delivered each order. The files hide rider names.

No delivery times are used here, only the inputs. Two answers are produced:
  * "pattern": riders told apart only by the slow nine-week wave in their rating.
  * "tracked": riders with the same pattern are also followed from one drop to the next pickup.
The final model averages both, because each is better for some riders.
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd
from numba import njit

WEEKS = np.arange(18)
WAVE = 0.06                                   # every rating moves up and down by this much


# ---------- rating patterns ----------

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
    """Every weekly sequence of rounded ratings that some rider could show (stored as rating x 10)."""
    found = {}
    for base in np.arange(3.3, 5.1, .01):
        for shift in np.arange(0, 2 * np.pi, 2 * np.pi / 40):
            rating = np.minimum(base + WAVE * np.sin(2 * np.pi * WEEKS / period + shift), 5.)
            shown = np.round(np.floor(np.round(rating / step, 6) + .5) * step * 10).astype(int)
            found[tuple(shown)] = True
    return np.array(list(found))


def fit_patterns(job):
    """Explain one group's weekly ratings with k riders, for each k asked for."""
    name, week, shown, patterns, sizes = job
    counts = np.zeros((18, 52))
    np.add.at(counts, (week, shown), 1)
    patterns = patterns[np.isin(patterns, np.unique(shown)).all(1)]
    grid = np.zeros((len(patterns), 18, 52), np.float32)
    grid[np.arange(len(patterns))[:, None], WEEKS[None], patterns] = 1
    grid = grid.reshape(len(patterns), -1)
    target, per_week = counts.ravel(), np.repeat(counts.sum(1), 52)
    weight = np.repeat(1 / np.maximum(counts.sum(1), 1), 52) * counts.sum() / 18
    results = {}
    for k in sizes:
        best = (1e18,)
        for seed in range(12):
            chosen = list(np.random.default_rng(seed).integers(0, len(patterns), k))
            share = np.full(k, 1. / k)
            for _ in range(12):
                before = list(chosen)
                for i in range(k):
                    rest = target - sum(share[j] * grid[chosen[j]] for j in range(k) if j != i) * per_week
                    loss = (share[i] ** 2 * (grid @ (weight * per_week ** 2))
                            - 2 * share[i] * (grid @ (weight * per_week * rest)))
                    chosen[i] = int(np.argmin(loss))
                a = np.stack([grid[i] * per_week for i in chosen], 1)
                share = np.linalg.lstsq(np.r_[a * np.sqrt(weight)[:, None], np.eye(k) * 5],
                                        np.r_[target * np.sqrt(weight), np.ones(k) / k * 5], rcond=None)[0]
                share = np.clip(share, .03, 1)
                share /= share.sum()
                if chosen == before:
                    break
            error = target - np.stack([grid[i] * per_week for i in chosen], 1) @ share
            loss = (weight * error * error).sum()
            if loss < best[0]:
                covered = np.max([grid[i] for i in chosen], 0)
                best = (loss, patterns[chosen], float((target * (1 - covered)).sum() / target.sum()))
        results[k] = best
    return name, results


def pattern_ids(df, group):
    period = rating_period(df, group)
    shown = np.round(df["rider_rating"].values * 10).astype(int)
    patterns = {"A": possible_patterns(period, .1), "B": possible_patterns(period, .5)}
    jobs = []
    for name, rows in group.groupby(group).indices.items():
        if name[0] == "C":
            continue                          # partner C: one rider per group already
        k = int(df.iloc[rows].groupby("week")["rider_rating"].nunique().max())
        jobs.append((name, df["week"].values[rows], shown[rows], patterns[name[0]], (k, k + 1)))
    with Pool() as pool:
        fits = dict(pool.map(fit_patterns, jobs, chunksize=1))
    ids, chosen = group.astype(object).copy(), {}
    for name, results in fits.items():
        small, large = (results[k] for k in sorted(results))
        use = large if small[2] > .01 or large[0] < .5 * small[0] - 100 else small
        rows = np.flatnonzero(group.values == name)
        fits_row = use[1][:, df["week"].values[rows]] == shown[rows][None]
        ids.iloc[rows] = [f"{name}#" + ("".join(map(str, np.flatnonzero(fits_row[:, j]))) or f"r{shown[rows[j]]}")
                          for j in range(len(rows))]
        chosen[name] = use[1]
    return ids, chosen, patterns


# ---------- following riders through the day ----------

STEP_EDGES = np.r_[0, .5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 14, 20, 40]
GAP_EDGES = np.r_[-1e4, -60, -40, -30, -20, -15, -10, -5, 0, 5, 10, 20, 40, 80, 160, 320, 1e5]
GAP_WIDTH = np.r_[60, 20, 10, 10, 5, 5, 5, 5, 5, 5, 10, 20, 40, 80, 160, 400]


def learn_habits(df, group):
    """How far and how soon riders start the next order, from groups that contain a single rider."""
    ratings = df.groupby([group, "week"])["rider_rating"].nunique().groupby(level=0).max()
    size = group.value_counts()
    single = [g for g in ratings.index if ratings[g] == 1 and g[0] != "B" and size[g] > 800]
    s = df[group.isin(single)].assign(group=group).sort_values(["group", "minute"])
    g = s.groupby(["group", "day"])
    step = np.hypot(s["restaurant_x"] - g["drop_x"].shift(), s["restaurant_y"] - g["drop_y"].shift())
    gap = s["minute"] - g["minute"].shift() - g["rough_minutes"].shift()
    first = s[g.cumcount() == 0]
    home = first.groupby("group")[["restaurant_x", "restaurant_y"]].median()
    from_home = np.hypot(first["restaurant_x"] - first["group"].map(home["restaurant_x"]),
                         first["restaurant_y"] - first["group"].map(home["restaurant_y"]))

    def log_density(x):
        c = np.histogram(x.dropna(), STEP_EDGES)[0] + .5
        return np.log(c / c.sum() / (np.pi * (STEP_EDGES[1:] ** 2 - STEP_EDGES[:-1] ** 2)))

    c = np.histogram(gap.dropna(), GAP_EDGES)[0] + 1.
    return log_density(step), log_density(from_home), np.log(c / c.sum() / GAP_WIDTH)


@njit
def _bin(x, edges):
    return min(max(np.searchsorted(edges, x, side="right") - 1, 0), len(edges) - 2)


@njit
def beam_search(day, x, y, u, v, minute, busy, hour_bin, hour_score, home, fits, step_s, home_s, gap_s,
                step_e, gap_e, riders, width):
    """Assign a day's orders to riders, keeping the `width` best partial answers after each order."""
    n = len(x)
    out = np.zeros(n, np.int64)
    total, start = 0., 0
    while start < n:
        end = start
        while end < n and day[end] == day[start]:
            end += 1
        m = end - start
        last = np.full((width, riders), -1, np.int64)
        score = np.full(width, -1e18)
        score[0] = 0
        kept = 1
        parent, who = np.zeros((m, width), np.int64), np.zeros((m, width), np.int64)
        for a in range(m):
            i = start + a
            options = np.empty(kept * riders)
            for b in range(kept):
                for k in range(riders):
                    j = last[b, k]
                    if j < 0:
                        s = home_s[_bin(np.hypot(x[i] - home[k, 0], y[i] - home[k, 1]), step_e)] - 6.5
                    else:
                        s = (step_s[_bin(np.hypot(x[i] - u[j], y[i] - v[j]), step_e)]
                             + gap_s[_bin(minute[i] - minute[j] - busy[j], gap_e)])
                    options[b * riders + k] = score[b] + s + fits[k, i] + hour_score[k, hour_bin[i]]
            order = np.argsort(-options)
            new_last, new_score, c = np.full((width, riders), -1, np.int64), np.full(width, -1e18), 0
            for q in range(min(width * 3, len(order))):
                if c >= width:
                    break
                b, k = order[q] // riders, order[q] % riders
                repeated = False
                for z in range(c):
                    same = True
                    for r in range(riders):
                        if new_last[z, r] != (i if r == k else last[b, r]):
                            same = False
                            break
                    if same:
                        repeated = True
                        break
                if repeated:
                    continue
                new_last[c] = last[b]
                new_last[c, k] = i
                new_score[c] = options[order[q]]
                parent[a, c], who[a, c] = b, k
                c += 1
            last, score, kept = new_last, new_score, c
        b = 0
        total += score[0]
        for a in range(m - 1, -1, -1):
            out[start + a] = who[a, b]
            b = parent[a, b]
        start = end
    return out, total


def shift_templates(hours):
    """Riders take 2.6 times more orders in an 8.5 hour busy shift. One row per possible shift start."""
    usual = np.histogram(hours, np.arange(0, 24.01, .25))[0].astype(float)
    usual /= usual.sum()
    middle = np.arange(0, 24, .25) + .125
    busy = np.array([np.where(((middle - s) % 24) < 8.5, 2.6, 1.) for s in np.arange(0, 24, .25)])
    return np.log(busy) - np.log((busy * usual).sum(1))[:, None]


def track_group(job):
    name, seed, q, patterns, habits, templates = job
    k, rng = len(patterns), np.random.default_rng(seed)
    columns = ["restaurant_x", "restaurant_y", "drop_x", "drop_y", "minute", "rough_minutes"]
    arrays = [q[c].values.astype(float) for c in columns]
    day, hour_bin = q["day"].values.astype(np.int64), np.floor(q["hour"].values * 4).astype(np.int64)
    early = q.groupby("day").head(k)[["restaurant_x", "restaurant_y"]].values
    home = early[rng.choice(len(early), k, replace=len(early) < k)].copy()
    hour_score = templates[rng.integers(0, 96, k)] * .5
    shown = np.round(q["rider_rating"].values * 10).astype(int)
    fits = np.where(patterns[:, q["week"].values] == shown[None], 0., -5.)
    best = (-1e18, None)
    for turn in range(16):                    # assign orders, then re-learn each rider's hours and home
        who, total = beam_search(day, *arrays, hour_bin, hour_score, home, fits, *habits,
                                 STEP_EDGES, GAP_EDGES, k, 40 if turn < 14 else 120)
        scores = []
        for r in range(k):
            fit = templates @ np.bincount(hour_bin[who == r], minlength=96)
            p = np.exp(fit - fit.max())
            scores.append(np.log(p / p.sum() @ np.exp(templates)))
        hour_score = np.stack(scores) * min(1, (turn + 1) / 5)
        first = pd.DataFrame({"who": who, "day": day, "x": arrays[0], "y": arrays[1]}).groupby(["who", "day"]).first().reset_index()
        for r in range(k):
            rows = first["who"] == r
            if rows.sum() > 3:
                home[r] = first.loc[rows, ["x", "y"]].median().values
        if total > best[0] and turn >= 7:
            best = (total, who.copy())
    return name, best[0], best[1], q.index.values


def tracked_ids(df, group, ids, chosen, patterns, seeds=4):
    """Split groups whose riders share a rating pattern."""
    habits, templates = learn_habits(df, group), shift_templates(df["hour"].values)
    shown = np.round(df["rider_rating"].values * 10).astype(int)
    unclear = ids.str.contains(r"#(?:r|\d\d)").groupby(group).mean()
    size, refit = group.value_counts(), []
    for name, now in chosen.items():
        k = max(len(now), int(round(size[name] / 120 / 8.8)))      # riders deliver about 8.8 orders a day
        if unclear[name] > .02 or k > len(now):
            rows = np.flatnonzero(group.values == name)
            refit.append((name, df["week"].values[rows], shown[rows], patterns[name[0]], (k,)))
    with Pool() as pool:
        final = {name: next(iter(r.values()))[1] for name, r in pool.map(fit_patterns, refit, chunksize=1)}
        jobs = [(name, seed, df[group == name].sort_values("minute"), final[name], habits, templates)
                for name in final for seed in range(seeds)]
        jobs.sort(key=lambda j: -len(j[2]) * len(j[3]) ** 2)
        best = {}
        for name, total, who, index in pool.imap(track_group, jobs, chunksize=1):
            if name not in best or total > best[name][0]:
                best[name] = (total, who, index)
    out = ids.copy()
    for name, (_, who, index) in best.items():
        out.loc[index] = [f"{name}~{r}" for r in who]
    return out


def find_riders(df):
    group = group_names(df)
    df["rough_minutes"] = np.minimum(14 + 3 * df["route_km"], 75)  # a fixed guess, not learned from answers
    ids, chosen, patterns = pattern_ids(df, group)
    return {"pattern": ids, "tracked": tracked_ids(df, group, ids, chosen, patterns)}
