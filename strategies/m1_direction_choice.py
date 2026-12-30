"""One pre-entry choice between the frozen and mirrored regular schedules, UTC+0."""
from collections import Counter, defaultdict, deque
from itertools import groupby
from math import log, tanh

import numpy as np

from .m1_clock_replay import PERIODS, replay
from .m1_directional import changes, threshold
from .m1_execution import costlier, net, valid
from .m1_fixed_clock import load, read, write
from .m1_idle_swing import prepare
from .m1_market import FILES, prefix
from .m1_recover31 import paired
from .m1_reverse_signals import opposite
from .m1_setup import span
from .m1_swing_context import completed


RANGE = ("scale", "previous", "used")
MODELS = {"range": RANGE, "context": RANGE+("leg", "breakout", "margin", "h1", "h4")}


def structure(times, close, unit, side):
    """Only the latest uninterrupted run. Measure a break in the confirmed leg's direction."""
    gaps = np.flatnonzero(np.diff(times) != 1)
    start = int(gaps[-1])+1 if gaps.size else 0
    prices = close[start:].tolist()
    moves = deque(changes(prices, unit), maxlen=2)
    result = dict(leg=0, breakout=0, margin=0.)
    if not moves:
        return result
    pivot, _, direction = moves[-1]
    result["leg"] = side*direction
    if len(moves) == 2:
        level = prices[moves[0][0]]
        if any(direction*(p-level) > 0 for p in prices[pivot:]):
            dist = prices[-1]-level
            result["breakout"] = side*direction*(1 if direction*dist > 0 else -1)
            result["margin"] = tanh(side*dist/unit)
    return result


def features(day, k, side, prior, history):
    unit = threshold(history)
    q, times = day.q, day.times[:len(day.q.close)]
    price = int(q.close[k-1])
    used = int(q.high[:k].max()-q.low[:k].min())
    state = dict(scale=log(unit/100), previous=tanh(history[-1]/(8*unit)-1),
                 used=tanh(used/(8*unit)))
    state.update(structure(times[:k], q.close[:k], unit, side))
    for width, key in ((60, "h1"), (240, "h4")):
        totals, _ = completed(times, q.close, width, prior[width])
        if not totals[k-1]:
            return None
        state[key] = side*int(np.sign(20*price-int(totals[k-1])))
    return state


def collect(days, plans, pairs):
    history = deque(maxlen=20)
    prior, rows, alternatives = {60: [], 240: []}, {}, {}
    counts = Counter()
    for d, day in days.items():
        if d in plans:
            base = prepare(day, plans[d])
            if not base or len(history) != 20:
                return None
            off = int(day.times[base[0][0]] < 360)
            regular = base[off:]
            if not regular:
                return None
            k, side, entry, stop = regular[0][:4]
            if not 0 < k < day.cutoff or day.times[k] != day.times[k-1]+1:
                return None
            # The decision sees neither the entry quote nor a later paper stop/retry.
            x = features(prefix(day, k), k, side, prior, history)
            if not x or x != features(day, k, side, prior, history):
                return None
            inverse = opposite(day, regular, counts)
            if not inverse or inverse[0][0] != k:
                return None
            other = base[:off]+inverse
            if (not all(map(valid, other))
                    or any(a[4] >= b[0] for a, b in zip(other, other[1:]))):
                return None
            pair = dict(entry=day.q.stamps[k], side=side, original=sum(map(net, regular)),
                        inverse=sum(map(net, inverse)))
            if pairs.get(d) != pair:
                return None
            # Separate the first pair from subsequent paper trades for attribution only.
            rows[d] = dict(date=d, signal=day.q.stamps[k-1], features=x,
                           first_delta=net(inverse[0])-net(regular[0]),
                           risk=20*(side*(entry-stop)+30), **pair,
                           delta=pair["inverse"]-pair["original"])
            alternatives[d] = other
        for width in prior:
            _, prior[width] = completed(day.times, day.q.close, width, prior[width])
        history.append(span(day))
    if rows.keys() == pairs.keys() == plans.keys():
        return rows, alternatives, counts
    return None


def forecast(rows, mode):
    """Expanding prior years, fixed ridge penalty, P&L in cents. No first-year switches."""
    keys = MODELS[mode]
    def matrix(sample):
        return np.array([[1., *(r["features"][k] for k in keys)] for r in sample])
    past, fits = [], {}
    for year, items in groupby(rows, key=lambda r: r["date"][:4]):
        test = list(items)
        if past:
            x, y = matrix(past), np.array([r["delta"] for r in past], dtype=float)
            penalty = np.eye(x.shape[1])*20
            penalty[0, 0] = 0
            beta = np.linalg.solve(x.T@x+penalty, x.T@y)
            means = float(y.mean())
            predictions = (matrix(test)@beta).tolist()
            fits[year] = dict(n=len(past), last=past[-1]["date"], mean=means,
                              weights=dict(zip(("intercept", *keys), beta.tolist())))
        else:
            means, predictions = None, [None]*len(test)
        for row, prediction in zip(test, predictions, strict=True):
            row.update(mean=means, predicted=prediction,
                       switch=prediction is not None and prediction > 0)
        past.extend(test)
    return fits


def choose(day, base, other, switch):
    """Recover the replay cost surcharge from the first original fill, including early orders."""
    if not switch:
        return base
    k, side, paid = base[0][:3]
    quote = int(day.q.op[k])+(int(day.q.spread[k-1]) if side > 0 else 0)
    extra = side*(paid-quote)-10
    return other if not extra else tuple(costlier(t, extra) for t in other)


def score(rows):
    evaluated = [r for r in rows if r["predicted"] is not None]
    switched = [r for r in evaluated if r["switch"]]
    large = [r for r in switched if r["original"] >= r["risk"] and r["delta"] < 0]
    first = sum(r["first_delta"] for r in switched)
    paper = sum(r["delta"] for r in switched)
    def rmse(key):
        if evaluated:
            return float(np.mean([(r[key]-r["delta"])**2 for r in evaluated])**.5)
    return dict(n=len(rows), evaluated=len(evaluated), mean_rmse=rmse("mean"),
                rmse=rmse("predicted"), signals=len(switched),
                better=sum(r["delta"] > 0 for r in switched),
                rescued=sum(r["original"] < 0 < r["inverse"] for r in switched),
                spoiled=sum(r["original"] > 0 > r["inverse"] for r in switched),
                both_negative=sum(max(r["original"], r["inverse"]) < 0 for r in switched),
                large=len(large), large_delta=sum(r["delta"] for r in large),
                paper=paper, first=first, retries=paper-first)


def measure(name, period, rows, alternative, days, fits, counts):
    ref = read("base_"+period+"_books")
    books = read(name+"_books")
    fills = defaultdict(list)
    for trade in read(name+"_trades"):
        fills[trade["entry"][:10]].append(trade)
    for d, row in rows.items():
        actual = [t for t in fills[d] if t["ounces"] == 20 and t["entry"] >= row["entry"]]
        changed = bool(actual and actual[0]["side"] != row["side"])
        if changed:
            expected = [t for t in alternative[d] if days[d].times[t[0]] >= 360]
            if not row["switch"] or len(actual) > len(expected):
                return None
            for fill, tr in zip(actual, expected):
                if ((fill["entry"], fill["side"], fill["price"], fill["stop"]) !=
                        (days[d].q.stamps[tr[0]], tr[1], tr[2], tr[3])):
                    return None
        row["actual"] = changed
    changes_by_start = {k: paired(ref[k][-1], b[-1]) for k, b in books.items()}
    old, new = ref["base-0-0"][-1], books["base-0-0"][-1]
    for d, row in rows.items():
        row["actual_delta"] = new.get(d, 0)-old.get(d, 0)
    years = {y: score(list(g)) for y, g in groupby(rows.values(), lambda r: r["date"][:4])}
    report = dict(all_days=score(list(rows.values())), years=years, fits=fits,
                  switched=sum(r["actual"] for r in rows.values()), conflicts=counts,
                  comparisons=changes_by_start, observations=rows)
    print(name, report["all_days"], report["switched"], changes_by_start["base-0-0"], flush=True)
    return write(name+"_audit", report)


def run(mode):
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        print("Rebuild UTC+0 data before choosing directions")
        return
    history = []
    for period, warmup, start, end in PERIODS:
        name = "choice_"+mode+"_"+period
        plans = read("base_"+period+"_plans")
        days = load(index["days"], warmup, end)
        sample = collect(days, plans, read("direction_pairs_"+period))
        if not sample or plans.keys() != {d for d in days if d >= start}:
            print("Incomplete pair, invalid trade or prefix mismatch", period)
            return
        rows, alternative, counts = sample
        history.extend(rows.values())
        fits = forecast(history, mode)
        print(name, "paper", score(list(rows.values())), flush=True)

        def planner(day, base):
            return choose(day, base, alternative[day.date], rows[day.date]["switch"])

        if not replay(days, plans, start, name, exit_plan=planner, writer=write):
            return
        if not measure(name, period, rows, alternative, days, fits, counts):
            print("Execution mismatch", period)
            return
        del sample, days, alternative
    return True


if __name__ == "__main__":
    import sys
    for variant in sys.argv[1:] or MODELS:
        if variant not in MODELS or not run(variant):
            break
