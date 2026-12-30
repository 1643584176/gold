"""Observe frozen price boxes at swing confirmations. No trade filters."""
import json
from collections import deque
from itertools import groupby
from math import tanh

import numpy as np

from .m1_directional import changes
from .m1_market import ROOT, get_day, quote_index, save
from .m1_swing_blend import MODELS, features, fit, report, sigmoid


def bounds(points, unit):
    """Two alternating highs and lows must revisit distinct price zones."""
    if len(points) < 4:
        return None
    a, b, c, d = points
    lo, hi = sorted(((a, c), (b, d)), key=min)
    if max(lo) >= min(hi) or max(abs(a-c), abs(b-d)) > unit:
        return None
    return min(lo), max(hi)


def contexts(closes, times, unit):
    """Classify against the box known before this confirmation, then update."""
    box = None
    turns = deque(maxlen=4)
    start = 0
    left = False
    previous = -1
    shift = 0
    for pivot, signal, side in changes(closes, unit):
        if times[signal]-times[start] != signal-start:
            box = None
            turns.clear()
            shift = 0
            left = False
            start = signal
        price = int(closes[signal])
        state = dict(kind="none", shift=0, location=0., width=0.)
        if box:
            low, high, formed = box
            path = closes[previous+1:signal+1]
            left = left or bool(np.any((path > high) | (path < low)))
            side_of_box = int(price > high)-int(price < low)
            if side_of_box:
                kind = "outward" if side*side_of_box > 0 else "inward"
            else:
                kind = "returned" if left else "inside"
            state = dict(kind=kind, low=low, high=high, formed=formed, shift=side*shift,
                         location=tanh(side*(2*price-high-low)/(high-low)),
                         width=tanh((high-low)/unit-2))
        yield signal, side, state
        previous = signal
        if pivot < start:
            continue
        turns.append(int(closes[pivot]))
        fresh = bounds(turns, unit)
        if fresh and (not box or left):
            low, high = fresh
            shift = 0 if not box else (int(low > box[0] and high > box[1])-
                                       int(low < box[0] and high < box[1]))
            box = low, high, signal
            left = price > high or price < low
            turns.clear()


def attach(events, index):
    """Use continuous close paths between confirmations to detect exits."""
    for date, group in groupby(events, key=lambda r: r["date"]):
        rows = list(group)
        day = get_day(date, index)
        end = day.cutoff-1
        moves = list(contexts(day.q.close[:end], day.times[:end], rows[0]["unit"]))
        if len(moves) != len(rows):
            return False
        for r, (i, side, info) in zip(rows, moves):
            if r["bar"] != day.q.stamps[i] or r["side"] != side or r["price"] != day.q.close[i]:
                return False
            r["box"] = info
    return True


def evaluate(events, daily):
    columns = []
    for r in events:
        x = features(r, daily.get(r["date"]))
        state = r["box"]
        x.update({k: state[k] for k in ("shift", "location", "width")})
        x.update({k: int(state["kind"] == k) for k in ("outward", "inward", "returned", "inside")})
        columns.append(x)
    extra = ("shift", "location", "width", "outward", "inward", "returned", "inside")
    groups = {"h1": ("side", "h1"), "h1_box": ("side", "h1")+extra,
              "blend": MODELS["interactions"], "blend_box": MODELS["interactions"]+extra}
    y = np.asarray([r["large"] for r in events], dtype=float)
    years = np.asarray([int(r["date"][:4]) for r in events])
    rows = []
    for year in sorted(set(years[years >= 2020])):
        train = (years < year) & np.isfinite(y)
        test = np.flatnonzero(years == year)
        predictions = {}
        for name, keys in groups.items():
            x = np.asarray([[1]+[r[k] for k in keys] for r in columns], dtype=float)
            beta = fit(x[train], y[train])
            if beta is None:
                return None
            predictions[name] = sigmoid(x[test]@beta)
        for j, i in enumerate(test):
            r = events[i]
            rows.append(dict(bar=r["bar"], large=r["large"], side=r["side"], box=r["box"],
                             p={key: float(v[j]) for key, v in predictions.items()}))
    return rows


def summary(rows):
    return {k: report([r for r in rows if r["box"]["kind"] == k])
            for k in ("none", "inside", "returned", "outward", "inward")}


def main():
    events = json.loads((ROOT/"swing_context.json").read_text(encoding="utf-8"))["observations"]
    days = json.loads((ROOT/"range_memory.json").read_text(encoding="utf-8"))["observations"]
    if not attach(events, quote_index()):
        print("Check swing history")
        return
    rows = evaluate(events, {r["date"]: r for r in days})
    if not rows:
        print("Fit failed")
        return
    years = {y: report(list(batch)) for y, batch in groupby(rows, key=lambda r: r["bar"][:4])}
    print(save("swing_boxes", dict(early=summary([dict(r, p={}) for r in events if r["date"] < "2020"]),
                                   overall=report(rows), groups=summary(rows), years=years, rows=rows)))
    print(report(rows))


if __name__ == "__main__":
    main()
