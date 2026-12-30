"""Do repeated short extensions precede a large price-defined leg?"""
from collections import Counter, defaultdict, deque
from statistics import median

import numpy as np

from .m1_directional import changes, threshold
from .m1_market import get_day, quote_index, save
from .m1_range_memory import profile
from .m1_setup import span
from .m1_swing_blend import MODELS, features, fit, report, sigmoid
from .m1_swing_boxes import contexts
from .m1_swing_context import completed, geometry


GROUPS = ("first", "zero", "one", "many")
BOX = ("shift", "location", "width", "outward", "inward", "returned", "inside")
BACKGROUND = MODELS["interactions"] + BOX
COUNTS = ("one", "many")
BASE = ("side", "first")
PANELS = {"price": BASE, "counts": BASE+COUNTS, "h1": BASE+("h1",),
          "h1_counts": BASE+("h1",)+COUNTS, "context": BACKGROUND+("first",),
          "context_counts": BACKGROUND+("first",)+COUNTS}


def signals(op, close, times, unit):
    """One continuous run. Finish the previous leg before classifying this one."""
    pivots = deque(maxlen=3)
    previous = None
    streak = 0
    for pivot, b, side in changes(close, unit):
        if previous is not None:
            k, old_side = previous
            reached = np.any(old_side*(close[k:b]-op[k]) >= unit)
            streak = 0 if reached else streak+1
        group = GROUPS[min(2, streak)+1] if previous is not None else "first"
        pivots.append(pivot)
        yield dict(signal=b, side=side, group=group, streak=None if previous is None else streak,
                   before=side*int(close[b]-close[pivot]),
                   pattern=geometry(close, times, pivots, b))
        previous = b+1, side


def outcome(op, close, high, low, b, side, unit, reason):
    """Target from the next open. Reversal from the best close since confirmation."""
    k = b+1
    if k >= len(close):
        return dict(large=None, end=reason, adverse=None, elapsed=0)
    origin = int(op[k])
    best = side*int(close[b])
    adverse = 0
    status = reason
    for j in range(k, len(close)):
        level = side*int(close[j])
        best = max(best, level)
        adverse = max(adverse, side*(origin-int(low[j] if side > 0 else high[j])))
        if best-level >= unit:
            status = "reversal"
            break
        if level-side*origin >= 4*unit:
            status = "target"
            break
    return dict(large={"target": True, "reversal": False}.get(status), end=status,
                adverse=adverse, elapsed=j-k+1)


def observe(day, averages, prior, unit):
    q, t, end = day.q, day.times, day.cutoff
    edges = [0, *(np.flatnonzero(np.diff(t[:end]) != 1)+1).tolist(), end]
    for start, stop in zip(edges, edges[1:]):
        op, close, high, low, times = (v[start:stop] for v in (q.op, q.close, q.high, q.low, t))
        reason = "gap" if stop < end else "cutoff"
        boxes = contexts(close, times, unit)
        for event, (i, side, box) in zip(signals(op, close, times, unit), boxes, strict=True):
            b = start+i
            if i != event["signal"] or side != event["side"]:
                yield None
                return
            price = int(close[i])
            alignment = [int(np.sign(side*(20*price-int(a[b])))) if a[b] else None for a in averages]
            event.update(unit=unit, alignment=alignment)
            x = features(event, prior)
            x.update({key: box.get(key, int(box["kind"] == key)) for key in BOX})
            x.update({g: int(event["group"] == g) for g in ("first", *COUNTS)})
            result = outcome(op, close, high, low, i, side, unit, reason)
            yield dict(bar=q.stamps[b], unit=unit, side=side, before=event["before"],
                       group=event["group"], streak=event["streak"], band=prior["band"],
                       h1=alignment[0], box=box["kind"], features=x, **result)


def collect(days):
    recent = deque(maxlen=21)
    history = {60: [], 240: []}
    rows = []
    for day in days:
        averages = []
        for width in history:
            values, history[width] = completed(day.times, day.q.close, width, history[width])
            averages.append(values)
        if not 0 < day.cutoff < len(day.times):
            continue
        if day.date >= "2017" and len(recent) == 21:
            unit = threshold([r["width"] for r in list(recent)[-20:]])
            prior = profile(day.date, recent)
            for r in observe(day, averages, prior, unit):
                if r is None:
                    return None
                rows.append(r)
        recent.append(dict(width=span(day), gap=bool(np.any(np.diff(day.times[:day.cutoff+1]) != 1))))
    return rows


def predict(rows):
    years = np.asarray([int(r["bar"][:4]) for r in rows])
    y = np.asarray([r["large"] for r in rows], dtype=float)
    for r in rows:
        r["p"] = {}
    for name, keys in PANELS.items():
        x = np.asarray([[1]+[r["features"][k] for k in keys] for r in rows], dtype=float)
        for year in sorted(set(years[years >= 2020])):
            train = (years < year) & np.isfinite(y)
            if len(np.unique(y[train])) < 2:
                return False
            beta = fit(x[train], y[train])
            if beta is None:
                return False
            test = np.flatnonzero(years == year)
            for i, value in zip(test, sigmoid(x[test]@beta)):
                rows[i]["p"][name] = float(value)
    return True


def describe(rows):
    known = [r for r in rows if r["large"] is not None]
    stats = dict(total=len(rows), ends=Counter(r["end"] for r in rows))
    if known:
        for key in ("before", "adverse"):
            stats[key] = median(r[key]/r["unit"] for r in known)
    return stats


def summary(rows):
    return dict(all=report(rows), groups={g: describe([r for r in rows if r["group"] == g])
                                          for g in GROUPS})


def paired(rows):
    """Paired differences in out-of-year Brier scores and many-minus-zero rates."""
    comparisons = (("price", "counts"), ("h1", "h1_counts"), ("context", "context_counts"))
    months = defaultdict(lambda: np.zeros(8))
    for r in rows:
        y, p = r["large"], r["p"]
        if y is None:
            continue
        a = months[r["bar"][:7]]
        a[0] += 1
        for j, (base, extra) in enumerate(comparisons, 1):
            a[j] += (p[extra]-y)**2-(p[base]-y)**2
        if r["group"] in ("zero", "many"):
            j = 4 if r["group"] == "many" else 6
            a[j:j+2] += [y, 1]
    n = len(months)
    samples = np.random.default_rng(20261229).multinomial(n, np.full(n, 1/n), size=10000)
    totals = samples@np.array(list(months.values()))
    out = {key: np.quantile(totals[:, j]/totals[:, 0], [.025, .975]).tolist()
           for j, (_, key) in enumerate(comparisons, 1)}
    ok = totals[(totals[:, 5] > 0) & (totals[:, 7] > 0)]
    if len(ok):
        delta = 100*(ok[:, 4]/ok[:, 5]-ok[:, 6]/ok[:, 7])
        out["many_minus_zero_pp"] = np.quantile(delta, [.025, .975]).tolist()
    return out


def main():
    index = quote_index()
    days = (get_day(d, index) for d in sorted(index) if "2016-10-01" <= d <= "2026-12-23")
    rows = collect(days)
    if not rows or not predict(rows):
        print("Could not verify signals or fit forecasts")
        return
    early = [r for r in rows if r["bar"] < "2020"]
    current = [r for r in rows if r["bar"] >= "2020"]
    years = {y: summary([r for r in rows if r["bar"].startswith(y)])
             for y in sorted({r["bar"][:4] for r in rows})}
    print(save("swing_streak", dict(early=summary(early), main=summary(current), years=years,
                                   intervals=paired(current), rows=rows)))
    print(summary(current))


if __name__ == "__main__":
    main()
