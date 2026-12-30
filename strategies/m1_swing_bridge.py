"""Evaluate early versus late progress at the first reversal inside fixed barriers."""
import json
from collections import Counter, defaultdict
from itertools import groupby
from math import log1p, tanh

import numpy as np

from .m1_bridge_trade import reversals
from .m1_market import ROOT, get_day, quote_index, save
from .m1_swing_bipower import predict
from .m1_swing_duration import PHASE, evaluate, stable_fit


BASE = ("side", "position", "proximity", "best", "duration", "immediate",
        "inverse_steps", "single", "h1", "h4", *PHASE, "time_left", "vol")
MODELS = {"control": BASE, "shape": BASE+("area",)}
PAIRS = {"area": ("control", "shape")}


def barriers(op, close, r, reason):
    k, side = r["b"]+1, r["side"]
    width, origin = 4*r["unit"], r["origin"]
    if k >= len(close):
        return "no_open_"+reason, None, None
    entry = int(op[k])
    if abs(entry-origin) >= width:
        return "past_boundary", None, None

    def resolve(center, distance):
        hit = np.flatnonzero(np.abs(close[k:]-center) >= distance)
        if not hit.size:
            return reason, len(close)-1
        j = k+int(hit[0])
        return ("same" if side*(int(close[j])-center) > 0 else "opposite"), j

    return "open", resolve(origin, width), resolve(entry, width-abs(entry-origin))


def features(r, start, now):
    f = {k: now[k] for k in (*PHASE, "time_left", "vol")}
    position = r["endpoint"]/(4*r["unit"])
    # H1/H4 in the second record are expressed relative to the reversal.
    f.update(side=r["side"], position=position, proximity=abs(position),
             best=r["peak"]/(4*r["unit"]), duration=log1p(r["steps"])/log1p(1440),
             immediate=int(r["steps"] == 1), inverse_steps=start["inverse_steps"],
             single=start["single"], h1=-now["h1"], h4=-now["h4"], area=tanh(r["area"]))
    return f


def observe(day, context, unit):
    q, end = day.q, day.cutoff
    edges = [*(np.flatnonzero(np.diff(day.times[:end]) != 1)+1).tolist(), end]
    events = {r["bar"]: r for r in context}
    rows, free = [], {"fixed": 0, "symmetric": 0}
    for r in reversals(q.op[:end], q.close[:end], day.times[:end], unit):
        a, b = r["a"], r["b"]
        start, now = events.get(q.stamps[a]), events.get(q.stamps[b])
        if not start or not now or start["end"] != "reversal" or now["side"] != -r["side"]:
            return None
        z = next(e for e in edges if e > b)
        state, fixed, symmetric = barriers(q.op[:z], q.close[:z], r, "gap" if z < end else "cutoff")
        row = dict(r, bar=q.stamps[b], launch=q.stamps[a], state=state, first=not rows,
                   features=features(r, start["features"], now["features"]),
                   predictions={}, labels={})
        for name, result in (("fixed", fixed), ("symmetric", symmetric)):
            row[name] = result[0] if result else state
            separate = a >= free[name]
            row[name+"_separate"] = separate
            if separate:
                free[name] = result[1] if result else b
            hit = result and result[0] in ("same", "opposite")
            row["labels"][name+"_hit"] = hit
            row["labels"][name+"_same"] = result[0] == "same" if hit else None
        if fixed and (fixed[0] != start["path"] or
                      (start["hit"] and start["hit"] != q.stamps[fixed[1]])):
            return None
        rows.append(row)
    return rows


def study(rows):
    current = [r for r in rows if r["bar"] >= "2020"]
    months = sorted({r["bar"][:7] for r in current})
    out = {}
    for name in ("fixed", "symmetric"):
        stats = {}
        for suffix in ("hit", "same"):
            target = name+"_"+suffix
            events = [dict(bar=r["bar"], features=r["features"], large=r["labels"][target],
                           p={}) for r in rows]
            estimates = predict(events, MODELS, fitter=stable_fit)
            if not estimates:
                return None
            for r, event in zip(rows, events):
                r["predictions"][target] = event["p"]
            stats[suffix] = dict(coefficients=estimates)
            for key, part in (("all", current), ("first", [r for r in current if r["first"]]),
                              ("separate", [r for r in current if r[name+"_separate"]]),
                              ("up", [r for r in current if r["side"] == 1]),
                              ("down", [r for r in current if r["side"] == -1])):
                stats[suffix][key] = evaluate(part, target, months, models=MODELS, pairs=PAIRS)
        groups = defaultdict(Counter)
        for r in current:
            group = ("immediate" if r["steps"] == 1 else "ahead" if r["area2"] > 0
                     else "behind" if r["area2"] < 0 else "equal")
            groups[group][r[name]] += 1
        out[name] = dict(stats, groups=groups)
    return dict(out, early=Counter(r["state"] for r in rows if r["bar"] < "2020"),
                current=Counter(r["state"] for r in current), rows=rows)


def main():
    prior = json.loads((ROOT/"swing_streak.json").read_text(encoding="utf-8"))["rows"]
    units = {r["bar"][:10]: r["unit"] for r in prior}
    del prior
    signals = json.loads((ROOT/"swing_sides.json").read_text(encoding="utf-8"))["rows"]
    index, rows = quote_index(), []
    for date, batch in groupby(signals, key=lambda r: r["bar"][:10]):
        found = observe(get_day(date, index), list(batch), units[date])
        if found is None:
            print("Reversal mismatch", date)
            return
        rows.extend(found)
    out = study(rows)
    if not out:
        print("Bridge model failed")
        return
    print(save("swing_bridge", out))


if __name__ == "__main__":
    main()
