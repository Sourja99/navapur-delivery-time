"""Run every step in order."""
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

from . import corrections, data, riders, river, timemodel


def rmse(error):
    return float(np.sqrt(np.mean(np.square(error))))


def run(train_path="data/train.csv", test_path="data/test.csv", hide=0., seeds=(0, 1), log=print):
    """Return a dictionary with the orders, the river, the riders and the predictions.

    hide=0.2 hides the answers of a random 20% of training orders from every step, then scores on them.
    """
    began = time.time()
    say = lambda text: log(f"[{time.time() - began:4.0f} s] {text}")
    df, n = data.load(train_path, test_path)
    y = df["delivery_minutes"].values.astype(float).copy()
    truth, labelled = y.copy(), np.arange(n)
    if hide:
        hidden = np.random.default_rng(2026).random(n) < hide
        y[:n][hidden] = np.nan
        labelled = np.flatnonzero(~hidden)
    others = np.setdiff1d(np.arange(len(df)), labelled)
    say(f"{len(labelled):,} orders with answers, {len(others):,} to predict")

    # Guess the river, learn a model with it, move the river to fit better, and repeat.
    shape = river.FIRST_GUESS
    river.add_routes(df, shape)
    for turn in range(4):
        minutes, _, travel = timemodel.fit(timemodel.prepare(df, riders.group_names(df)), y, labelled, 8)
        say(f"river try {turn + 1}: training RMSE {rmse((y - minutes)[labelled]):.3f}")
        shape = river.improve_river(df, y, labelled, shape, minutes, travel)
        river.add_routes(df, shape)
    say(f"river found, bridges at latitudes {np.round(np.sort(shape[river.POINTS:]) / data.KM_PER_LAT + data.SOUTH, 3)}")

    rider_ids = riders.find_riders(df)
    say("riders: " + ", ".join(f"{k} {v.nunique()}" for k, v in rider_ids.items()))

    # Every training order gets its first-stage prediction from a model that never saw its answer.
    folds = list(KFold(5, shuffle=True, random_state=42).split(labelled))
    splits = [(labelled[a], labelled[b]) for a, b in folds] + [(labelled, others)]
    hour, answers = df["hour"].values, {}
    result = dict(df=df, n=n, y=truth, river=shape, riders=rider_ids, first={}, rows=labelled, others=others)
    inputs = {k: timemodel.prepare(df, v) for k, v in rider_ids.items()}
    jobs = [(k, s, seed) for k in rider_ids for s in range(6) for seed in seeds]
    fits = Parallel(n_jobs=-1)(delayed(timemodel.fit_all)(inputs[k], y, splits[s][0], hour, seed) for k, s, seed in jobs)
    for k in rider_ids:
        stage = np.zeros((len(df), 5))
        for (name, s, _), values in zip(jobs, fits):
            if name == k:
                stage[splits[s][1]] += values[splits[s][1]] / len(seeds)
        result["first"][k] = stage
        say(f"delivery-like model, {k} riders: RMSE {rmse((y - stage[:, 0])[labelled]):.3f}")

    tasks = [(k, fit, rest) for k in rider_ids for fit, rest in splits]
    features = {k: corrections.rider_day_features(df, rider_ids[k], result["first"][k], shape) for k in rider_ids}
    done = Parallel(n_jobs=max(1, (os.cpu_count() or 2) // 2))(
        delayed(corrections.correct)(features[k], df, rider_ids[k], y, fit, rest) for k, fit, rest in tasks)
    for (k, _, rest), (values, model) in zip(tasks, done):
        answers.setdefault(k, np.zeros(len(df)))[rest] = values
        result["model"] = model
    for k, p in answers.items():
        say(f"with corrections, {k} riders: RMSE {rmse((y - p)[labelled]):.3f}")
    final = np.mean(list(answers.values()), axis=0)
    result.update(final=final, cv=rmse((y - final)[labelled]))
    say(f"average of both: 5-fold RMSE {result['cv']:.3f}")
    if hide:
        rows = np.flatnonzero(hidden)
        result["hidden"] = rmse((truth - final)[rows])
        say(f"{len(rows):,} orders hidden from every step: RMSE {result['hidden']:.3f}")
    return result
