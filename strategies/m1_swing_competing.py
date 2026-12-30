"""First outcome after an idle directional confirmation. No trading decisions."""
import json
from collections import Counter, defaultdict, deque
from itertools import groupby
from math import log, tanh

import numpy as np

from .m1_directional import changes, threshold
from .m1_idle_swing import SOURCE
from .m1_market import ROOT, get_day, quote_index, save
from .m1_post_stop import earlier
from .m1_range_memory import profile
from .m1_setup import span
from .m1_swing_blend import sigmoid
from .m1_swing_context import completed
from .m1_swing_coverage import daily_orders
from .m1_swing_duration import PHASE, clock, evaluate, stable_fit


CAUSES = ("target", "original", "gap", "cutoff", "reversal")
BACKGROUND = ("side", "first", "after", "last_side", *PHASE, "time_left")
SPEED = ("efficiency", "inverse_steps", "single")
FULL = BACKGROUND + SPEED + ("vol", "h1", "h4")
MODELS = {"history": (), "background": BACKGROUND, "speed": BACKGROUND + SPEED,
          "direct": FULL, "competing": FULL}
PAIRS = {"all": ("history", "competing"), "price": ("background", "direct"),
         "context": ("speed", "direct"), "joint": ("direct", "competing"),
         "versus_clock": ("background", "competing")}


def resolve(op, close, times, k, side, unit, next_order, cutoff):
    """Orders at an open take priority. A target requires the following open too."""
    peak, origin = int(close[k-1])*side, int(op[k])*side
    for j in range(k, cutoff):
        if times[j]-times[j-1] != 1:
            return "gap", j-1
        if j == next_order:
            return "original", j
        level = side*int(close[j])
        peak = max(peak, level)
        if peak-level >= unit:
            if times[j+1]-times[j] != 1:
                return "reversal", j
            if j+1 == next_order:
                return "original", j+1
            return "reversal", j+1
        if level-origin >= 4*unit:
            if times[j+1]-times[j] != 1:
                return "gap", j
            if j+1 == next_order:
                return "original", j+1
            return "target", j+1
    return "cutoff", cutoff


def available(orders, k):
    """Only the status of orders that have already started may affect eligibility."""
    if any(i <= k <= j for i, j, _ in orders):
        return None
    past = [side for i, j, side in orders if j < k]
    return past[-1] if past else 0


def features(path, side, first, previous, levels, vol, bar):
    travel = int(np.abs(np.diff(path)).sum())
    if not travel:
        return None
    f = clock(bar)
    h1, h4 = (int(np.sign(side*(20*int(path[-1])-v))) if v else 0 for v in levels)
    f.update(side=side, first=int(first), after=int(previous != 0), last_side=side*previous,
             efficiency=side*int(path[-1]-path[0])/travel, inverse_steps=1/(len(path)-1),
             single=int(len(path) == 2), h1=h1, h4=h4, vol=vol)
    return {key: f[key] for key in FULL}


def observe(day, trades, frozen, unit, vol, averages):
    q, end, t = day.q, day.cutoff, day.times
    ix = {stamp: j for j, stamp in enumerate(q.stamps)}
    orders = [(ix[i], ix[j], side) for i, j, side, *_ in trades]
    edges = [0, *(np.flatnonzero(np.diff(t[:end]) != 1)+1).tolist(), end]
    rows, count, busy = [], 0, -1
    for a, z in zip(edges, edges[1:]):
        for n, (pivot, signal, side) in enumerate(changes(q.close[a:z], unit)):
            b = a+signal
            k = b+1
            if count >= len(frozen):
                return None
            old = frozen[count]
            count += 1
            if (q.stamps[b], side) != (old["bar"], old["side"]):
                return None
            if k >= z:
                continue
            last = available(orders, k)
            if last is None:
                continue
            # Recheck using only closed bars and order status as of this opening tick.
            seen = [(i, min(j, k), d) for i, j, d in orders if i <= k]
            prefix = list(changes(q.close[a:k], unit))
            if (available(seen, k) != last or len(prefix) != n+1 or
                    prefix[-1] != (pivot, signal, side)):
                return None
            x = features(q.close[a+pivot:k], side, n == 0, last, [v[b] for v in averages],
                         vol, q.stamps[b])
            if x is None or any(x[key] != value for key, value in old["features"].items()
                                if key in x):
                return None
            new = next((i for i, _, _ in orders if i > k), end+1)
            result, until = resolve(q.op, q.close, t, k, side, unit, new, end)
            separate = k > busy
            if separate:
                busy = until
            rows.append(dict(bar=q.stamps[b], entry=q.stamps[k], end=q.stamps[until],
                             cause=result, first=not rows, separate=separate, features=x,
                             labels={"complete": result == "target"}, predictions={}, selected={}))
    return rows if count == len(frozen) else None


def load(name):
    return json.loads((ROOT/(name+".json")).read_text(encoding="utf-8"))


def collect():
    early = "swing_competing_early_plans"
    if not (ROOT/(early+".json")).exists():
        prior = {day.date: plan for day, plan in earlier()}
        if not prior:
            return None
        save(early, prior)
    plans = {**load(early), **load(SOURCE.stem)}
    known = {date: list(group) for date, group in groupby(load("swing_sides")["rows"],
                                                          key=lambda r: r["bar"][:10])}
    if known.keys() != plans.keys():
        print("Different sets of quote days", len(known), len(plans))
        return None
    rows, history, past = [], deque(maxlen=21), {60: [], 240: []}
    index = quote_index()
    last_day = max(plans)
    for date in sorted(index):
        if not "2016-10-01" <= date <= last_day:
            continue
        day = get_day(date, index)
        levels = []
        for w in past:
            v, past[w] = completed(day.times, day.q.close, w, past[w])
            levels.append(v)
        if not 0 < day.cutoff < len(day.times):
            continue
        if date in plans:
            h = profile(date, history)
            unit = threshold([r["width"] for r in list(history)[-20:]])
            vol = tanh(log(h["previous"]/h["previous_ref"]))
            ref = plans[date]
            found = observe(day, daily_orders(ref), known[date], unit, vol, levels)
            if found is None:
                print("Confirmation mismatch", date)
                return None
            rows.extend(found)
        history.append(dict(width=span(day), gap=bool(np.any(np.diff(day.times[:day.cutoff+1]) != 1))))
    expected = [r for r in load("swing_coverage")["rows"] if r["stage"] in ("before", "after")]
    current = [r for r in rows if r["bar"] >= "2020"]
    if len(expected) != len(current) or any(
            old["bar"] != row["bar"] or (old.get("group") == "free")
            != row["labels"]["complete"] or (old["stage"] == "after") != row["features"]["after"]
            for old, row in zip(expected, current)):
        print("Different from original coverage")
        return None
    return rows


def softmax(x, beta):
    # The last class (reversal) is the reference, with zero logit.
    z = np.column_stack((x@beta.T, np.zeros(len(x))))
    p = np.exp(z-z.max(axis=1, keepdims=True))
    return p/p.sum(axis=1, keepdims=True)


def multinomial(x, y):
    """Jointly model mutually exclusive outcomes. Same ridge as the binary fits."""
    counts = y.sum(axis=0)
    if counts.min() < 1:
        return None
    m, d = y.shape[1]-1, x.shape[1]
    beta = np.zeros((m, d))
    beta[:, 0] = np.log(counts[:m]/counts[m])
    penalty = np.eye(d)*20
    penalty[0, 0] = 0

    def loss(b):
        z = x@b.T
        return (np.logaddexp.reduce(z, axis=1, initial=0.).sum() -
                (y[:, :m]*z).sum()+10*(b[:, 1:]**2).sum())

    for _ in range(60):
        p = softmax(x, beta)[:, :m]
        g = (p-y[:, :m]).T@x+beta@penalty
        if np.abs(g).max() < 1e-7:
            return beta
        h = np.empty((m, d, m, d))
        for a in range(m):
            for b in range(a+1):
                w = p[:, a]*((a == b)-p[:, b])
                block = x.T@(w[:, None]*x)
                if a == b:
                    block += penalty
                h[a, :, b, :] = block
                h[b, :, a, :] = block.T
        step = np.linalg.solve(h.reshape(m*d, m*d), g.ravel()).reshape(m, d)
        old = loss(beta)
        for n in range(25):
            candidate = beta-step/(2**n)
            if loss(candidate) <= old+1e-10:
                beta = candidate
                break
        else:
            return None
    return None


def forecast(rows):
    years = np.array([int(r["bar"][:4]) for r in rows])
    y = np.eye(len(CAUSES))[[CAUSES.index(r["cause"]) for r in rows]]
    fits = defaultdict(dict)
    for name, keys in MODELS.items():
        x = np.array([[1, *(r["features"][k] for k in keys)] for r in rows], dtype=float)
        for year in sorted(set(years[years >= 2020].tolist())):
            train = years < year
            test = np.flatnonzero(years == year)
            if name == "competing":
                beta = multinomial(x[train], y[train])
                if beta is None:
                    return None
                p = softmax(x, beta)
                for i in test:
                    rows[i]["probabilities"] = dict(zip(CAUSES, p[i].tolist()))
                scores = p[:, 0]
            else:
                beta = stable_fit(x[train], y[train, 0])
                if beta is None:
                    return None
                scores = sigmoid(x@beta)
            threshold90 = float(np.quantile(scores[train], .9))
            fits[year][name] = dict(coefficients=beta.tolist(), cutoff=threshold90,
                                    train=int(train.sum()))
            for i in test:
                rows[i]["predictions"]["complete"][name] = float(scores[i])
                if keys:
                    rows[i]["selected"][name] = bool(scores[i] >= threshold90)
    return fits


def performance(rows, name):
    def tally(batch):
        return dict(n=len(batch), hits=sum(r["cause"] == "target" for r in batch),
                    expected=sum(r["predictions"]["complete"][name] for r in batch))

    def by_year(batch):
        return groupby(batch, key=lambda r: r["bar"][:4])

    out = tally(rows)
    out["years"] = {year: tally(list(g)) for year, g in by_year(rows)}
    if name == "history":
        return out
    # Each year's highest decile is a ranking audit only. The other filter is frozen in advance.
    ranked = []
    for _, batch in by_year(rows):
        ranked_year = sorted(batch, key=lambda r: -r["predictions"]["complete"][name])
        ranked.extend(ranked_year[:len(ranked_year)//10])
    for key, part in (("ranking", ranked), ("prior", [r for r in rows if r["selected"][name]])):
        out[key] = tally(part)
        out[key]["years"] = {year: tally(list(g)) for year, g in by_year(part)}
    limits = [.01, .02, .04, .08]
    bins = [[] for _ in range(len(limits)+1)]
    for r in rows:
        bins[sum(r["predictions"]["complete"][name] >= b for b in limits)].append(r)
    out["calibration"] = [tally(part) for part in bins]
    return out


def study(rows):
    for r in rows:
        r["predictions"] = {"complete": {}}
        r["selected"] = {}
    fits = forecast(rows)
    if not fits:
        return None
    current = [r for r in rows if r["bar"] >= "2020"]
    months = sorted({r["bar"][:7] for r in current})
    samples = {}
    for key, part in (("all", current), ("first", [r for r in current if r["first"]]),
                      ("separate", [r for r in current if r["separate"]]),
                      ("up", [r for r in current if r["features"]["side"] > 0]),
                      ("down", [r for r in current if r["features"]["side"] < 0])):
        scores = evaluate(part, "complete", months, models=MODELS, pairs=PAIRS)
        samples[key] = dict(scores, causes=Counter(r["cause"] for r in part),
                            counts={name: performance(part, name) for name in MODELS})
    return dict(samples=samples, fits=fits, keys=MODELS, causes=CAUSES, rows=rows,
                early=Counter(r["cause"] for r in rows if r["bar"] < "2020"))


def main():
    rows = collect()
    if not rows:
        print("Event audit failed")
        return
    result = study(rows)
    if not result:
        print("Annual fit failed")
        return
    print(save("swing_competing", result))


if __name__ == "__main__":
    main()
