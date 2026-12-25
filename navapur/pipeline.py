"""Run every step in order."""
import os
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from . import corrections, data, riders, river, shifts, timemodel, tracking

HARDEST = ["B|Scooty|-1", "B|Bike|-1"]        # the largest groups of look-alike riders get extra care
ANSWERS = 8                                   # believable rider splits that are averaged at the end
SHARED = {}                                   # tables the worker processes read; set before they start


def rmse(error):
    return float(np.sqrt(np.mean(np.square(error))))


def in_parallel(work, jobs, **tables):
    """Run work(job) on every processor core. The worker processes can read `tables` from SHARED."""
    SHARED.update(tables)
    with Pool() as pool:
        return pool.map(work, jobs, chunksize=1)


def first_names(df, patterns):
    """Name riders by group and rating pattern. Look-alikes still share a name, which then ends in '?'."""
    group = riders.group_names(df)
    names, week, shown = group.astype(object).copy(), df["week"].values, np.round(df["rider_rating"].values * 10).astype(int)
    unclear = {}
    for name, p in patterns.items():
        rows = np.flatnonzero(group.values == name)
        fits = p[:, week[rows]] == shown[rows][None]
        if len(p) > 1:
            labels = ["".join(map(str, np.flatnonzero(f))) for f in fits.T]
            if (fits.sum(0) != 1).mean() < .004:
                labels = [str(f.argmax()) for f in fits.T]
                names.iloc[rows] = [f"{name}#{q}" for q in labels]
            else:
                names.iloc[rows] = [f"{name}?{q}" for q in labels]
                unclear[name] = rows[np.argsort(df["minute"].values[rows], kind="stable")]
    return names, unclear


def _fit(job):
    names, seed, rows = job
    return timemodel.fit_all(SHARED["df"], names, SHARED["y"], rows, SHARED["shape"], seed)


def _competition(job):
    """For every group: how attractive riders outside the group were for each of its orders."""
    names, times, rows, share = job
    s = SHARED
    t = tracking.Tracker(s["df"], s["y"], s["shape"], s["choice"]).with_times(times, rows)
    clear = None if share is None else ~names.str.contains("?", regex=False).values
    pulls, who = t.everyone(names.values.astype(str), clear)
    everyone, out = pulls.sum(1) * (share or 1), {}
    for name, ix in s["unclear"].items():
        own = np.array([w.startswith((name + "~", name + "#")) for w in who])
        out[name] = tracking.OTHERS * np.maximum(everyone - pulls[:, own].sum(1), .05)[ix].astype(float)
    return out


def _split(job):
    f, name, seed, rows, times, others, who, careful, samples = job
    s = SHARED
    t = tracking.Tracker(s["df"], s["y"], s["shape"], s["choice"]).with_times(times, rows)
    ix, patterns = s["unclear"][name], s["patterns"][name]
    if careful:
        score, answers = t.polish(ix, patterns, others, seed, who)
    else:
        score, answers = t.split(ix, patterns, others, seed, who, samples)
    return f, name, score, answers


def track(names, times, known, seeds, warm, samples=0, share=None, groups=None):
    """Split the unclear groups, separately for every fold. Returns ANSWERS lists of rider names per fold.

    warm: also start from the present names. groups: only these, with the slower but better polish.
    """
    unclear, jobs = SHARED["unclear"], []
    others = in_parallel(_competition, [(n[0], t, k, share) for n, t, k in zip(names, times, known)])
    for f in range(len(names)):
        for name in groups or unclear:
            now = names[f][0].iloc[unclear[name]].str.split("~").str[-1].astype(int).values if warm else None
            for seed in range(0 if warm else 1, seeds + 1):
                jobs.append((f, name, seed, known[f], times[f], others[f][name], None if seed else now, bool(groups), samples))
    jobs.sort(key=lambda j: -len(unclear[j[1]]) * len(SHARED["patterns"][j[1]]))
    found = {}
    for f, name, score, answers in in_parallel(_split, jobs):
        found.setdefault((f, name), []).append((score, answers))
    out = [[n.copy() for n in (v * ANSWERS)[:ANSWERS]] for v in names]
    for (f, name), v in found.items():
        v.sort(key=lambda a: -a[0])
        # Polished groups: use the best separate answers. Others: the best answer and small variations of it.
        answers = [a[1][0] for a in v] if groups else v[0][1]
        for j in range(ANSWERS):
            out[f][j].iloc[unclear[name]] = [f"{name}~{r}" for r in answers[j % len(answers)]]
    return out


def learn_city_rules(df, y, names, stage, rows):
    """How orders spread over a shift, and how the city picks a rider. Both come from riders we are sure about."""
    size = names.value_counts()
    sure = {u for u in size.index[size > 500] if "?" not in u and not (u[0] == "B" and "~" in u)}
    shape = shifts.learn_shape(df, names, stage, y, rows, sure)
    start = shifts.find_shifts(df, names, stage, y, rows, shape)[0][:, 1]
    starts = {u: start[i[0]] for u, i in names.groupby(names).indices.items() if u in sure}
    return shape, tracking.learn_choice(df, names, stage[0].astype(float), starts)


def _features(job):
    names, seed, rows, rest = job
    s = SHARED
    stage = timemodel.fit_all(s["df"], names, s["y"], rows, s["shape"], seed)["stage"]
    f = corrections.rider_day_features(s["df"], names, stage, s["river"])
    return corrections.add_past_misses(f, s["df"], names, s["y"], rows).iloc[rest]


def _correct(job):
    a, fit_rows, rest, compare = job
    x = SHARED["features"][a]
    if compare:
        x = corrections.add_comparison(x, SHARED["features"])
    return corrections.correct(x, SHARED["y"], fit_rows, rest)


def run(train_path="data/train.csv", test_path="data/test.csv", hide=0., log=print):
    """Return a dictionary with the orders, the river, the riders and the predictions.

    hide=0.2 hides the answers of a random 20% of training orders from every step, then scores on them.
    """
    began = time.time()
    say = lambda text: log(f"[{time.time() - began:4.0f} s] {text}")
    df, n = data.load(train_path, test_path)
    y = np.r_[df["delivery_minutes"].values[:n].astype(float), np.full(len(df) - n, np.nan)]
    truth, labelled = y.copy(), np.arange(n)
    if hide:
        hidden = np.random.default_rng(2026).random(n) < hide
        y[:n][hidden] = np.nan
        labelled = np.flatnonzero(~hidden)
    others = np.setdiff1d(np.arange(len(df)), labelled)
    say(f"{len(labelled):,} orders with answers, {len(others):,} to predict")

    # Guess the river, learn a model with it, move the river to fit better, and repeat.
    line = river.FIRST_GUESS
    river.add_routes(df, line)
    for turn in range(4):
        minutes, _, travel = timemodel.fit(timemodel.prepare(df, riders.group_names(df)), y, labelled, 8)
        say(f"river try {turn + 1}: training RMSE {rmse((y - minutes)[labelled]):.3f}")
        line = river.improve_river(df, y, labelled, line, minutes, travel)
        river.add_routes(df, line)
    say(f"river found, bridges at latitudes {np.round(np.sort(line[river.POINTS:]) / data.KM_PER_LAT + data.SOUTH, 3)}")

    patterns = riders.find_patterns(df)
    names, unclear = first_names(df, patterns)
    everyone = sum(len(p) for p in patterns.values()) + riders.group_names(df)[df["partner"] == "C"].nunique()
    say(f"{everyone} riders, {len(unclear)} groups with look-alikes")

    # Every training order is predicted by a model that never saw its answer. So everything that uses answers,
    # also telling look-alike riders apart, runs once per fold, and once with all answers for the test orders.
    splits = [(labelled[a], labelled[b]) for a, b in KFold(5, shuffle=True, random_state=42).split(labelled)]
    splits.append((labelled, others))
    known = [a for a, _ in splits]
    share = everyone / (everyone - sum(len(patterns[g]) for g in unclear))
    SHARED.update(df=df, y=y, river=line, unclear=unclear, patterns=patterns, shape=shifts.first_guess())
    plain = timemodel.fit(timemodel.prepare(df, names), y, labelled, 10)
    SHARED["shape"], SHARED["choice"] = learn_city_rules(df, y, names, plain, labelled)
    say("learned how orders spread over a shift and how the city picks riders")

    def score(times):
        return rmse(np.concatenate([(y - t["minutes"])[b] for t, (_, b) in zip(times[:5], splits)]))

    names = [[names] for _ in splits]
    for turn in (1, 2):
        times = in_parallel(_fit, [(v[0], 0, k) for v, k in zip(names, known)])
        say(f"delivery-like model before rider round {turn}: 5-fold RMSE {score(times):.3f}")
        names = track(names, times, known, seeds=4, warm=turn > 1, samples=0 if turn == 1 else ANSWERS - 1,
                      share=share if turn == 1 else None)
        say(f"rider round {turn} done")
    times = in_parallel(_fit, [(v[0], 0, k) for v, k in zip(names, known)])
    say(f"delivery-like model before the last rider round: 5-fold RMSE {score(times):.3f}")
    names = track(names, times, known, seeds=ANSWERS - 1, warm=True, groups=HARDEST)
    say("last rider round done")

    jobs = [(names[f][a], a, *splits[f]) for a in range(ANSWERS) for f in range(6)]
    parts = in_parallel(_features, jobs)
    features = [pd.concat(parts[6 * a:6 * a + 6]).sort_index() for a in range(ANSWERS)]
    first = np.mean([x["minutes"].values for x in features], 0)
    say(f"delivery-like model, average of {ANSWERS}: 5-fold RMSE {rmse((y - first)[labelled]):.3f}")
    jobs = [(a, *splits[f], compare) for a in range(ANSWERS) for compare in (False, True) for f in range(6)]
    final = np.zeros(len(df))
    for (_, _, rest, _), (values, model) in zip(jobs, in_parallel(_correct, jobs, features=features)):
        final[rest] += values / (2 * ANSWERS)
    say(f"with corrections: 5-fold RMSE {rmse((y - final)[labelled]):.3f}")
    kitchen, travel = (np.mean([x[c].values for x in features], 0) for c in ("kitchen_part", "travel_part"))
    detailed = final.copy()
    for f, (fit_rows, rest) in enumerate(splits):
        final[rest] = corrections.steady_erratic(detailed, y, kitchen, travel, names[f][0], fit_rows, rest)
    result = dict(df=df, n=n, y=truth, river=line, riders=names, features=features, first=first, rows=labelled,
                  others=others, model=model, final=final, cv=rmse((y - final)[labelled]), shape=SHARED["shape"])
    say(f"steadier for erratic riders: 5-fold RMSE {result['cv']:.3f}")
    if hide:
        rows = np.flatnonzero(hidden)
        result["hidden"] = rmse((truth - final)[rows])
        say(f"{len(rows):,} orders hidden from every step: RMSE {result['hidden']:.3f}")
    return result
