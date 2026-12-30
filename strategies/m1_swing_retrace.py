"""After a large leg's first reversal, which equidistant close comes first?"""
import json
from collections import Counter, defaultdict, deque
from itertools import groupby
from math import tanh

import numpy as np

from .m1_directional import changes
from .m1_market import ROOT, get_day, quote_index, save
from .m1_swing_blend import fit, sigmoid
from .m1_swing_boxes import contexts


BACKGROUND = ("side", "h1", "h4", "extension", "vol")
MODELS = {"side": ("side",), "averages": BACKGROUND[:3], "background": BACKGROUND,
          "structure": BACKGROUND+("trend", "prior", "box")}


def boundary(start, peak, price, level, side):
    if level is None or side*(start-level) > 0 or side*(peak-level) <= 0:
        return 0
    return 1 if side*(price-level) > 0 else -1


def setups(op, close, times, unit):
    """One uninterrupted run. Freeze the box visible at the original confirmation."""
    turns = deque(maxlen=4)
    previous = None
    for (pivot, b, side), (_, _, box) in zip(changes(close, unit),
                                             contexts(close, times, unit), strict=True):
        turns.append(int(close[pivot]))
        if previous is not None:
            i, edge = previous
            d = -side
            start, peak = list(turns)[-2:]
            price = int(close[b])
            # First passage must precede the reversal, even with a large opening jump.
            extension = d*(peak-int(op[i+1]))
            if extension >= 4*unit and np.any(d*(close[i+1:b]-op[i+1]) >= 4*unit):
                old = turns[-3] if len(turns) >= 3 else None
                trend = (int(d*(start-turns[0]) > 0 and d*(peak-old) > 0)
                         if len(turns) == 4 else None)
                yield dict(i=i, b=b, side=d, unit=unit, start=start, peak=peak,
                           price=price, extension=extension, old=old, edge=edge,
                           trend=trend, prior=boundary(start, peak, price, old, d),
                           box=boundary(start, peak, price, edge, d))
        previous = b, box.get("high" if side == 1 else "low")


def resolve(op, close, event, reason):
    k, side = event["b"]+1, event["side"]
    if k == len(close):
        return dict(end="no_open", stop=reason, origin=None, distance=None, elapsed=0)
    origin = int(op[k])
    distance = side*(event["peak"]-origin)
    end, elapsed = "past_peak", 0
    if distance > 0:
        end = reason
        for elapsed, price in enumerate(close[k:], 1):
            move = side*(int(price)-origin)
            if abs(move) >= distance:
                end = "recover" if move > 0 else "extend"
                break
    return dict(end=end, origin=origin, distance=distance, elapsed=elapsed)


def observe(day, signals):
    q, t, end = day.q, day.times, day.cutoff
    unit = signals[0]["unit"]
    by_bar = {r["bar"]: r for r in signals}
    expected = [(a["bar"], b["bar"]) for a, b in zip(signals, signals[1:])
                if a["large"] and b["group"] != "first"]
    rows = []
    edges = [0, *(np.flatnonzero(np.diff(t[:end]) != 1)+1).tolist(), end]
    for a, z in zip(edges, edges[1:]):
        op, close = q.op[a:z], q.close[a:z]
        for e in setups(op, close, t[a:z], unit):
            bar = q.stamps[a+e["b"]]
            r = by_bar.get(bar)
            if not r or r["side"] != -e["side"] or r["unit"] != unit:
                return None
            result = resolve(op, close, e, "gap" if z < end else "cutoff")
            # Cached alignments point along the reversal. Express them along the old leg.
            f = r["features"]
            rows.append(dict(**e, **result, first=not rows, bar=bar, launch=q.stamps[a+e["i"]],
                             h1=-f["h1"], h4=-f["h4"], vol=f["vol"], band=r["band"]))
    if expected != [(r["launch"], r["bar"]) for r in rows]:
        return None
    return rows


def inputs(row):
    x = dict(row)
    x["extension"] = tanh(row["extension"]/row["unit"]-4)
    x["trend"] = row["trend"] or 0
    if row["old"] == row["edge"]:
        x["box"] = 0
    return x


def predict(rows):
    years = np.array([int(r["bar"][:4]) for r in rows])
    y = np.array([{"recover": 1., "extend": 0.}.get(r["end"], np.nan) for r in rows])
    for r in rows:
        r["p"] = {"half": .5}
    features = [inputs(r) for r in rows]
    for name, keys in MODELS.items():
        x = np.array([[1]+[f[k] for k in keys] for f in features], dtype=float)
        for year in sorted(set(years[years >= 2020])):
            train = (years < year) & np.isfinite(y)
            if len(np.unique(y[train])) < 2:
                return False
            beta = fit(x[train], y[train])
            if beta is None:
                return False
            idx = np.flatnonzero(years == year)
            for i, p in zip(idx, sigmoid(x[idx]@beta)):
                rows[i]["p"][name] = float(p)
    return True


def previous_range(rows):
    """Exploratory comparison using the pre-existing daily range bands."""
    months = defaultdict(lambda: np.zeros(4))
    for r in rows:
        m = months[r["bar"][:7]]
        if r["end"] in ("recover", "extend"):
            i = 0 if r["band"] == "large" else 2
            m[i:i+2] += [int(r["end"] == "recover"), 1]
    n = len(months)
    draws = np.random.default_rng(20261229).multinomial(n, np.full(n, 1/n), 10000)
    sums = draws@np.array(list(months.values()))
    ok = sums[(sums[:, 1] > 0) & (sums[:, 3] > 0)]
    out = {name: Counter(r["end"] for r in rows if (r["band"] == "large") == flag)
           for name, flag in (("large", True), ("other", False))}
    if len(ok):
        gap = ok[:, 0]/ok[:, 1]-ok[:, 2]/ok[:, 3]
        out["difference_pp"] = np.quantile(100*gap, [.025, .975]).tolist()
    return out


def summarize(rows):
    out = dict(total=len(rows), ends=Counter(r["end"] for r in rows))
    if not rows or rows[0]["bar"] < "2020":
        return out
    out["previous_range"] = previous_range(rows)
    months = defaultdict(lambda: np.zeros(3+len(MODELS)))
    for r in rows:
        m = months[r["bar"][:7]]
        if r["end"] in ("recover", "extend"):
            y = int(r["end"] == "recover")
            m += [1, y, *((p-y)**2 for p in r["p"].values())]
    sums = np.array(list(months.values()))
    if sums[:, 0].sum() == 0:
        return out
    keys = list(rows[0]["p"])
    totals = sums.sum(axis=0)
    out["brier"] = dict(zip(keys, (totals[2:]/totals[0]).tolist()))
    n = len(months)
    draws = np.random.default_rng(20261229).multinomial(n, np.full(n, 1/n), 10000)@sums
    draws = draws[draws[:, 0] > 0]

    def interval(values):
        return np.quantile(values/draws[:, 0], [.025, .975]).tolist()

    out["recover_interval"] = interval(draws[:, 1])
    out["structure_minus"] = {key: interval(draws[:, -1]-draws[:, j+2])
                              for j, key in enumerate(keys[:-1])}
    return out


def main():
    index = quote_index()
    source = json.loads((ROOT/"swing_streak.json").read_text(encoding="utf-8"))["rows"]
    rows = []
    for date, group in groupby(source, key=lambda r: r["bar"][:10]):
        events = observe(get_day(date, index), list(group))
        if events is None:
            print("Mismatch with original large legs", date)
            return
        rows.extend(events)
    if not rows or not predict(rows):
        print("Could not fit yearly forecasts")
        return
    periods = {}
    for key, subset in (("early", [r for r in rows if r["bar"] < "2020"]),
                        ("main", [r for r in rows if r["bar"] >= "2020"])):
        periods[key] = dict(all=summarize(subset), first=summarize([r for r in subset if r["first"]]))
    print(save("swing_retrace", dict(**periods, rows=rows)))
    print(periods)


if __name__ == "__main__":
    main()
