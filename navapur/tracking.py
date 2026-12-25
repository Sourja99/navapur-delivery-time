"""Step 6. Which of several look-alike riders carried each order?

Riders with the same rating pattern are followed from order to order. The clues are:
  * the city mostly gives an order to the nearest rider who is free and on shift;
  * a rider starts every shift near home, and later waits where the last customer lives;
  * known delivery times (training orders only) show whose usual speed fits.
A beam search walks through all orders of a group in time and keeps the best partial answers. Then each
rider's shift, home and speed are learned again from the new split, and the search is repeated.
"""
import numpy as np
import torch
from numba import njit

from .shifts import AFTER_START, FAST_QUARTERS, FIRST_PICKUP, QUARTERS, clock_quarter, noise

USUAL_STARTS = (6.6, 8.7, 10.75, 15.65, 17.65)                               # hours at which shifts begin
STEP = np.r_[0, .3, .6, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 15, 40.]           # km to the restaurant
FREE = np.r_[-1e6, -60, -40, -30, -20, -15, -10, -7, -5, -3, -1, 1, 3, 5, 8, 12, 20, 30, 60, 120, 240, 480, 1e7]
SINCE = np.r_[0, .25, .5, .75, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 24.]          # hours since the shift began
BUSY_BINS = 8                                 # the first 8 bins of FREE: rider still on the last order
OUTLIER = 7.                                  # no single delivery time may count for more than this
OTHERS = .7                                   # how strongly riders outside the group compete for an order


@njit
def _bin(x, edges):
    return min(max(np.searchsorted(edges, x, side="right") - 1, 0), len(edges) - 2)


@njit
def _shift_day(minute, start):
    return np.floor((minute / 60 - start) / 24)


@njit
def _pull(k, i, j, x, y, u, v, minute, takes, start, home, C):
    """How attractive rider k is for order i, when order j was the rider's last one. Also: is it a first order?"""
    step, step_first, step_busy, free, since, since_first = C
    p = _bin((minute[i] / 60 - start[k]) % 24, SINCE)
    if j < 0 or _shift_day(minute[i], start[k]) != _shift_day(minute[j], start[k]):
        return step_first[_bin(np.hypot(x[i] - home[k, 0], y[i] - home[k, 1]), STEP)] + since_first[p], True
    f, d = _bin(minute[i] - minute[j] - takes[j], FREE), _bin(np.hypot(x[i] - u[j], y[i] - v[j]), STEP)
    return (step_busy[d] if f < BUSY_BINS else step[d]) + free[f] + since[p], False


@njit
def beam_search(x, y, u, v, minute, takes, fits, start, home, first_bonus, C, riders, width, others):
    n = len(x)
    last, score, kept = np.full((width, riders), -1, np.int64), np.full(width, -1e18), 1
    score[0] = 0
    parent, who = np.zeros((n, width), np.int32), np.zeros((n, width), np.int8)
    options, pull, bonus = np.empty(width * riders), np.empty(riders), np.empty(riders)
    for i in range(n):
        for b in range(kept):
            total = others[i]
            for k in range(riders):
                pull[k], first = _pull(k, i, last[b, k], x, y, u, v, minute, takes, start, home, C)
                bonus[k] = first_bonus[k, i] if first else 0.
                total += np.exp(pull[k])
            for k in range(riders):
                options[b * riders + k] = score[b] + pull[k] - np.log(total) + fits[k, i] + bonus[k]
        order = np.argsort(-options[:kept * riders])
        new_last, new_score, c = np.empty((width, riders), np.int64), np.full(width, -1e18), 0
        for q in range(min(width * 3, len(order))):
            if c >= width:
                break
            b, k, repeated = order[q] // riders, order[q] % riders, False
            for z in range(c):                # two answers with the same last orders have the same future
                if new_last[z, k] != i:
                    continue
                same = True
                for r in range(riders):
                    if r != k and new_last[z, r] != last[b, r]:
                        same = False
                        break
                if same:
                    repeated = True
                    break
            if repeated:
                continue
            new_last[c] = last[b]
            new_last[c, k] = i
            new_score[c], parent[i, c], who[i, c] = options[order[q]], b, k
            c += 1
        last, score, kept = new_last, new_score, c
    out, b = np.zeros(n, np.int64), 0
    for i in range(n - 1, -1, -1):
        out[i] = who[i, b]
        b = parent[i, b]
    return out, score[0]


@njit
def _walk(x, y, u, v, minute, takes, who, fits, start, home, first_bonus, C, riders, others):
    """Score of a finished split, and how attractive every rider was for every order."""
    n = len(x)
    pull, last, total = np.zeros((n, riders), np.float32), np.full(riders, -1), 0.
    for i in range(n):
        everyone, own = others[i], 0.
        for k in range(riders):
            s, first = _pull(k, i, last[k], x, y, u, v, minute, takes, start, home, C)
            pull[i, k] = np.exp(s)
            everyone += np.exp(s)
            if k == who[i]:
                own = s + fits[k, i] + (first_bonus[k, i] if first else 0.)
        total += own - np.log(everyone)
        last[who[i]] = i
    return total, pull


def _normal(miss, variance):
    return -.5 * miss * miss / variance - .5 * np.log(variance)


class Tracker:
    """Everything the search needs to know about the orders. `known` marks training orders that may be used."""

    def __init__(self, df, y, shape, choice):
        self.hour, self.minute = df["minute"].values / 60, df["minute"].values.astype(float)
        self.quarter, self.week = clock_quarter(df), df["week"].values
        self.place = [df[c].values.astype(float) for c in ("restaurant_x", "restaurant_y", "drop_x", "drop_y")]
        self.shown, self.y, self.C = np.round(df["rider_rating"].values * 10).astype(int), np.nan_to_num(y), choice
        usual = np.bincount(self.quarter, minlength=QUARTERS) + 1.
        profile = shape[AFTER_START]
        self.when = np.log(profile) - np.log((profile * usual / usual.sum()).sum(1))[:, None]
        self.start_bonus = np.full(QUARTERS, -6.)
        for c in USUAL_STARTS:
            self.start_bonus = np.maximum(self.start_bonus, -.5 * ((np.arange(QUARTERS) / 4 - c) / .25) ** 2)

    def with_times(self, times, rows):
        """times: 'rest', 'travel' and 'minutes' from timemodel.fit_all, for an average rider."""
        self.rest, self.travel, self.takes = times["rest"], times["travel"], times["minutes"]
        self.known = np.zeros(len(self.y), bool)
        self.known[rows] = True
        return self

    def arrays(self, ix):
        return [p[ix] for p in self.place] + [self.minute[ix], self.takes[ix]]

    def habits(self, who, ix, riders):
        """Learn each rider's shift, home and speed from the present split.

        Returns the log chance of every known delivery time under every rider, the extra for first orders, the
        shift starts and the homes.
        """
        n, quarter, hour, minute = len(ix), self.quarter[ix], self.hour[ix], self.minute[ix]
        x, y, u, v, _, takes = self.arrays(ix)
        fits, first_bonus, starts, homes = np.zeros((riders, n)), np.zeros((riders, n)), np.zeros(riders), np.zeros((riders, 2))
        quick = AFTER_START[:, quarter] < FAST_QUARTERS
        left, t, known = self.y[ix] - self.rest[ix], self.travel[ix], self.known[ix]
        variance = lambda ride: .85 * (noise(self.rest[ix], ride) + .53)
        late_first = np.maximum(FIRST_PICKUP - self.rest[ix], 0)
        step, step_first, step_busy, free, _, _ = self.C
        for r in range(riders):
            a = np.flatnonzero(who == r)
            if len(a) < 12:
                starts[r], homes[r] = USUAL_STARTS[r % 5], (x.mean(), y.mean())
                continue
            day = np.floor((hour[a][None] - np.arange(QUARTERS)[:, None] / 4) / 24)
            opens = np.c_[np.ones(QUARTERS, bool), day[:, 1:] != day[:, :-1]]
            # Clue 1: when the orders come. Clue 2: with the right start, first orders lie close to one home.
            far = np.r_[0, np.hypot(x[a][1:] - u[a][:-1], y[a][1:] - v[a][:-1])]
            wait = np.r_[9999, minute[a][1:] - minute[a][:-1] - takes[a][:-1]]
            d, f = np.searchsorted(STEP, far, side="right") - 1, np.searchsorted(FREE, wait, side="right") - 1
            d, f = np.clip(d, 0, len(STEP) - 2), np.clip(f, 0, len(FREE) - 2)
            going_on = np.where(f < BUSY_BINS, step_busy[d], step[d]) + free[f]
            score = self.when @ np.bincount(quarter[a], minlength=QUARTERS) + self.start_bonus
            tidy = np.full(QUARTERS, going_on.sum() - 1e3)
            for b in np.flatnonzero(score > score.max() - 60):
                hx, hy = np.median(x[a][opens[b]]), np.median(y[a][opens[b]])
                near = np.searchsorted(STEP, np.hypot(x[a][opens[b]] - hx, y[a][opens[b]] - hy), side="right") - 1
                tidy[b] = step_first[np.clip(near, 0, len(STEP) - 2)].sum() + going_on[~opens[b]].sum()
            score = score + tidy
            # Clue 3: the known delivery times, for every speed this rider might have.
            best, ok = (-1e18,), known[a]
            for speed in np.exp(np.arange(-.3, .31, .03)):
                late, late1, fast, fast1 = [
                    np.logaddexp(_normal(left - ride - wait1, variance(ride)), -OUTLIER)
                    for ride in (t * speed * 1.06, t * speed * .91) for wait1 in (0, late_first)]
                p, p1, q, q1 = (np.where(ok, l[a], 0) for l in (late, late1, fast, fast1))
                s = np.where(quick[:, a], np.where(opens, q1, q), np.where(opens, p1, p)).sum(1) + score
                b = s.argmax()
                if s[b] > best[0]:
                    best = (s[b], np.where(quick[b], fast, late), np.where(quick[b], fast1 - fast, late1 - late), b)
            # A few riders jump at random between very quick and very slow deliveries.
            for speed in np.exp(np.arange(-.3, .31, .06)):
                one, two = t * speed * .56, t * speed * 1.85 + 1.5
                l = np.logaddexp(np.log(.67) + _normal(left - one, variance(one)), np.log(.33) + _normal(left - two, variance(two) * 1.2))
                l = np.logaddexp(l, -OUTLIER)
                s = np.where(ok, l[a], 0).sum() + score.max()
                if s > best[0]:
                    best = (s, l, np.zeros(n), score.argmax())
            fits[r], first_bonus[r], b = np.where(known, best[1], 0), np.where(known, best[2], 0), best[3]
            starts[r], homes[r] = b / 4, (np.median(x[a][opens[b]]), np.median(y[a][opens[b]]))
        return fits, first_bonus, starts, homes

    def rating_fits(self, ix, patterns):
        fits = np.where(patterns[:, self.week[ix]] == self.shown[ix][None], 0., -60.)
        return np.where((fits == 0).any(0)[None], fits, 0.)

    def split(self, ix, patterns, others, seed, who=None, samples=0):
        """Share the orders `ix` (in time order) among len(patterns) riders. Returns (score, [split, other samples])."""
        k, rng, arrays, rating = len(patterns), np.random.default_rng(seed), self.arrays(ix), self.rating_fits(ix, patterns)
        run = lambda fits, starts, homes, bonus, width: beam_search(*arrays, fits, starts, homes, bonus, self.C, k, width, others)
        if who is None:                       # a random start: usual shift starts, homes where early orders came from
            starts, spots = np.array(USUAL_STARTS)[rng.choice(5, k, replace=k > 5)], np.stack(arrays[:2], 1)
            homes = spots[rng.choice(len(ix), k)]
            for r in range(k):
                early = np.flatnonzero((self.hour[ix] - starts[r]) % 24 < 1.)
                homes[r] = spots[rng.choice(early)] if len(early) else homes[r]
            who, _ = run(rating, starts, homes, np.zeros((k, len(ix))), 30)
            warm = False
        else:
            warm = True
        best, before = (-1e18,), None
        for turn in range(14):
            fits, bonus, starts, homes = self.habits(who, ix, k)
            if turn < 2 and not warm:         # places and hours first, delivery times later
                fits, bonus = np.zeros_like(fits), np.zeros_like(bonus)
            who, score = run(fits + rating, starts, homes, bonus, 30 if turn < 11 else 80)
            if score > best[0] and turn > 2:
                best = (score, who.copy(), fits, starts, homes, bonus)
            if turn > 4 and (before == who).all():
                break
            before = who
        out = [best[1]]
        for s in range(samples):              # other believable answers: blur the clues a little and search again
            blur = np.random.default_rng(1000 * seed + s).gumbel(size=(k, len(ix))) * .7
            out.append(run(best[2] + rating + blur, *best[3:], 30)[0])
        return best[0], out

    def total(self, who, ix, patterns, others):
        fits, bonus, starts, homes = self.habits(who, ix, len(patterns))
        return _walk(*self.arrays(ix), who, fits + self.rating_fits(ix, patterns), starts, homes, bonus, self.C, len(patterns), others)

    def polish(self, ix, patterns, others, seed, who=None, sweeps=2):
        """Re-split two riders at a time from fresh starts, and keep every change that raises the total score."""
        rng = np.random.default_rng(seed)
        if who is None:
            who = self.split(ix, patterns, others, seed)[1][0]
        score, pull = self.total(who, ix, patterns, others)
        for _ in range(sweeps):
            before, pairs = score, [(a, b) for a in range(len(patterns)) for b in range(a)]
            rng.shuffle(pairs)
            for a, b in pairs:
                part = np.flatnonzero((who == a) | (who == b))
                rest = others[part] + pull[part].sum(1) - pull[part, a] - pull[part, b]
                new = self.split(ix[part], patterns[[a, b]], rest, int(rng.integers(1e6)))[1][0]
                trial = who.copy()
                trial[part] = np.where(new == 0, a, b)
                new_score, new_pull = self.total(trial, ix, patterns, others)
                if new_score > score + 1:
                    who, score, pull = trial, new_score, new_pull
            if score - before < 5:
                break
        return self.split(ix, patterns, others, seed, who)

    def everyone(self, riders, only=None):
        """How attractive each rider in the city was for each order. Returns (orders x riders, rider names)."""
        use = np.arange(len(riders)) if only is None else np.flatnonzero(only)
        order = np.argsort(self.minute, kind="stable")
        names, number = np.unique(riders[use], return_inverse=True)
        who = np.full(len(riders), -1)
        who[use] = number
        starts, homes = np.zeros(len(names)), np.zeros((len(names), 2))
        for r in range(len(names)):
            ix = order[who[order] == r]
            _, _, s, h = self.habits(np.zeros(len(ix), int), ix, 1)
            starts[r], homes[r] = s[0], h[0]
        return self._pulls(order, who, starts, homes), names

    def _pulls(self, order, who, starts, homes):
        n, k = len(order), len(starts)
        out = np.empty((n, k), np.float32)
        out[order] = _all_pulls(*self.arrays(order), who[order], starts, homes, self.C, k)
        return out


@njit
def _all_pulls(x, y, u, v, minute, takes, who, start, home, C, riders):
    n = len(x)
    out, last = np.zeros((n, riders), np.float32), np.full(riders, -1)
    for i in range(n):
        for k in range(riders):
            out[i, k] = np.exp(_pull(k, i, last[k], x, y, u, v, minute, takes, start, home, C)[0])
        if who[i] >= 0:
            last[who[i]] = i
    return out


@njit
def _situations(x, y, u, v, minute, takes, who, start, home, riders):
    """For every order and rider: distance bin, waiting bin, shift-hour bin, and whether it would be a first order."""
    n = len(x)
    d, f, s, first = (np.zeros((n, riders), np.int64), np.zeros((n, riders), np.int64), np.zeros((n, riders), np.int64),
                      np.zeros((n, riders), np.bool_))
    last = np.full(riders, -1)
    for i in range(n):
        for k in range(riders):
            j = last[k]
            s[i, k] = _bin((minute[i] / 60 - start[k]) % 24, SINCE)
            first[i, k] = j < 0 or _shift_day(minute[i], start[k]) != _shift_day(minute[j], start[k])
            if first[i, k]:
                d[i, k] = _bin(np.hypot(x[i] - home[k, 0], y[i] - home[k, 1]), STEP)
            else:
                d[i, k] = _bin(np.hypot(x[i] - u[j], y[i] - v[j]), STEP)
                f[i, k] = _bin(minute[i] - minute[j] - takes[j], FREE)
        last[who[i]] = i
    return d, f, s, first


def learn_choice(df, riders, takes, starts):
    """Learn how the city picks a rider, from riders whose identity is certain.

    starts: {rider: hour the shift begins}. The model scores every rider for every order from the distance, the
    waiting time and the hours since the shift began, and learns to give the real rider the highest score.
    """
    names = list(starts)
    use = np.flatnonzero(riders.isin(names).values)
    use = use[np.argsort(df["minute"].values[use], kind="stable")]
    who, start = riders.iloc[use].map({u: i for i, u in enumerate(names)}).values.astype(int), np.array([starts[u] for u in names])
    x, y, u, v, minute = (df[c].values[use].astype(float) for c in ("restaurant_x", "restaurant_y", "drop_x", "drop_y", "minute"))
    home = np.zeros((len(names), 2))
    for r in range(len(names)):
        a = np.flatnonzero(who == r)
        day = np.floor((minute[a] / 60 - start[r]) / 24)
        a = a[np.r_[True, day[1:] != day[:-1]]]
        home[r] = np.median(x[a]), np.median(y[a])
    d, f, s, first = (torch.tensor(a) for a in _situations(x, y, u, v, minute, takes[use], who, start, home, len(names)))
    who = torch.tensor(who)
    torch.manual_seed(0)
    sizes = [len(STEP) - 1] * 3 + [len(FREE) - 1] + [len(SINCE) - 1] * 2
    w = [torch.zeros(k, requires_grad=True) for k in sizes]
    eager = torch.zeros(len(names), requires_grad=True)
    optimiser = torch.optim.Adam(w + [eager], lr=.05)
    for rate in (.08, .04, .015, .005):
        optimiser.param_groups[0]["lr"] = rate
        for r in (300 + torch.randperm(len(use) - 300)).split(512):
            step, step_first, step_busy, free, since, since_first = w
            going_on = torch.where(f[r] < BUSY_BINS, step_busy[d[r]], step[d[r]]) + free[f[r]] + since[s[r]]
            score = eager + torch.where(first[r], step_first[d[r]] + since_first[s[r]], going_on)
            loss = torch.nn.functional.cross_entropy(score, who[r]) + 1e-4 * sum((p ** 2).sum() for p in w + [eager])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    return tuple(p.detach().numpy().astype(float) for p in w)
