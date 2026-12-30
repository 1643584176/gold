"""Adjacency of absolute returns before a price-defined confirmation. No orders."""
import json
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np

from .m1_market import ROOT, get_day, quote_index, save
from .m1_swing_blend import fit, report, sigmoid
from .m1_swing_inside import REFERENCE, observe as frozen_events


BASE = REFERENCE+("efficiency", "inverse_steps", "single")
MODELS = {"control": BASE, "ratio": BASE+("adjacent",),
          "steps": REFERENCE+("inverse_steps", "single"),
          "inverse": REFERENCE+("efficiency", "inverse_steps"),
          "shuffled": BASE+("expected",), "order": BASE+("expected", "excess")}
PAIRS = {"adjacent": ("control", "ratio"), "magnitudes": ("control", "shuffled"),
         "ordering": ("shuffled", "order"), "length": ("efficiency", "control"),
         "efficiency_after_steps": ("steps", "control"),
         "inverse_only": ("efficiency", "inverse"), "single_flag": ("inverse", "control")}


def variation(path):
    """Unscaled bipower / squared variation, evaluated only on the closed prefix."""
    n = len(path)-1
    if n < 1 or np.any(path <= 0):
        return None
    moves = np.abs(np.log1p(np.diff(path)/path[:-1]))
    squared = float(moves@moves)
    if not squared:
        return None
    adjacent = float(moves[1:]@moves[:-1])/squared
    # In a uniform permutation each ordered pair is adjacent with probability 1/n.
    expected = max(0., (float(moves.sum())**2/squared-1)/n) if n > 1 else 0.
    return dict(steps=n, inverse_steps=1/n, single=int(n == 1), adjacent=adjacent,
                expected=expected, excess=adjacent-expected)


def observe(day, frozen, streak):
    if not frozen:
        return None
    events = frozen_events(day, streak) if streak else None
    if not events or len(events) != len(frozen):
        return None
    index = {stamp: i for i, stamp in enumerate(day.q.stamps)}
    for row, old in zip(events, frozen, strict=True):
        if row != {k: v for k, v in old.items() if k != "p"}:
            return None
        a, b = index[row["pivot"]], index[row["bar"]]
        if day.times[b]-day.times[a] != b-a:
            return None
        info = variation(day.q.close[a:b+1])
        if not info or info["single"] != (row["kind"] == "jump"):
            return None
        row["features"].update(info)
        row["p"] = {"efficiency": old["p"]["efficiency"]} if old["p"] else {}
    return events


def predict(rows, models=MODELS, *, fitter=fit):
    years = np.array([int(r["bar"][:4]) for r in rows])
    y = np.asarray([r["large"] for r in rows], dtype=float)
    estimates = {}
    for name, keys in models.items():
        x = np.array([[1, *(r["features"][k] for k in keys)] for r in rows], dtype=float)
        for year in sorted(set(years[years >= 2020].tolist())):
            train = (years < year) & np.isfinite(y)
            if len(np.unique(y[train])) < 2:
                return None
            beta = fitter(x[train], y[train])
            if beta is None:
                return None
            estimates.setdefault(year, {})[name] = dict(zip(("intercept", *keys), beta.tolist()))
            test = np.flatnonzero(years == year)
            for i, v in zip(test, sigmoid(x[test]@beta)):
                rows[i]["p"][name] = float(v)
    return estimates


def intervals(rows, months):
    totals = {m: np.zeros(1+len(PAIRS)) for m in months}
    for r in rows:
        y, p = r["large"], r["p"]
        if y is None:
            continue
        a = totals[r["bar"][:7]]
        a[0] += 1
        for i, (base, extra) in enumerate(PAIRS.values(), 1):
            a[i] += (p[extra]-y)**2-(p[base]-y)**2
    n = len(months)
    if not n:
        return {}
    draws = np.random.default_rng(20261229).multinomial(n, np.full(n, 1/n), size=10000)
    sampled = draws@np.array(list(totals.values()))
    ok = sampled[sampled[:, 0] > 0]
    if not len(ok):
        return {}
    return {k: np.quantile(ok[:, i]/ok[:, 0], [.025, .975]).tolist()
            for i, k in enumerate(PAIRS, 1)}


def rates(rows):
    buckets = defaultdict(Counter)
    for r in rows:
        f = r["features"]
        key = "single" if f["single"] else str(min(4, int(5*f["adjacent"])))
        buckets[key][r["end"]] += 1
    return buckets


def matched(rows):
    """Pair opposite ranks within comparable strata before inspecting either outcome."""
    cells = defaultdict(list)
    for r in rows:
        f = r["features"]
        if f["single"]:
            continue
        key = (r["bar"][:4], r["side"], f["h1"], f["h4"], f["first"],
               f["steps"], 20*r["before"]//r["travel"])
        cells[key].append(r)
    result = Counter()
    for cell in cells.values():
        ordered = sorted(cell, key=lambda r: r["features"]["adjacent"])
        for a, b in zip(ordered[:len(cell)//2], reversed(ordered)):
            if a["features"]["adjacent"] == b["features"]["adjacent"]:
                continue
            result["pairs"] += 1
            if a["large"] is None or b["large"] is None:
                continue
            result["known"] += 1
            result["lower"] += int(a["large"])
            result["higher"] += int(b["large"])
    return result


def summarize(rows, months):
    return dict(scores=report(rows), bands=rates(rows), matched=matched(rows),
                intervals=intervals(rows, months),
                years={y: report(list(g)) for y, g in groupby(rows, key=lambda r: r["bar"][:4])})


def duration_checks(current):
    """Describe completed path lengths. Never use the group boundaries for signals."""
    counts = defaultdict(Counter)
    for r in current:
        n = r["features"]["steps"]
        counts[n][r["end"]] += 1
    latest = current[-1]["bar"][:4]
    prior = [r for r in current if r["bar"][:4] < latest]
    months = sorted({r["bar"][:7] for r in prior})
    return dict(steps=counts, excluding_year=latest, prior=report(prior),
                intervals=intervals(prior, months),
                matched_years={y: matched(list(g)) for y, g in groupby(current, key=lambda r: r["bar"][:4])})


def analyze(rows):
    """Use the same forecasts for all evaluation subsets, then refit without single moves."""
    estimates = predict(rows)
    if not estimates:
        return None
    current = [r for r in rows if r["bar"] >= "2020"]
    months = sorted({r["bar"][:7] for r in current})
    samples = {"all": current, "first": [r for r in current if r["daily_first"]],
               "up": [r for r in current if r["side"] == 1],
               "down": [r for r in current if r["side"] == -1],
               "multi": [r for r in current if not r["features"]["single"]]}
    out = {name: summarize(part, months) for name, part in samples.items()}
    multi = [dict(r, p={}) for r in rows if not r["features"]["single"]]
    # The cached efficiency model used all training rows. Refit that reference too.
    refit = predict(multi, {**MODELS, "efficiency": REFERENCE+("efficiency",)})
    if not refit:
        return None
    out["refit_multi"] = summarize([r for r in multi if r["bar"] >= "2020"], months)
    early = [r for r in rows if r["bar"] < "2020"]
    out.update(early=dict(scores=report(early), bands=rates(early), matched=matched(early)),
               duration_checks=duration_checks(current),
               months=months, coefficients=estimates, refit_coefficients=refit, rows=rows)
    return out


def main():
    frozen = json.loads((ROOT/"swing_inside.json").read_text(encoding="utf-8"))["rows"]
    streak = json.loads((ROOT/"swing_streak.json").read_text(encoding="utf-8"))["rows"]
    if len(streak) != len(frozen):
        print("Unequal event counts")
        return
    index, rows = quote_index(), []
    for date, batch in groupby(frozen, key=lambda r: r["bar"][:10]):
        old = list(batch)
        found = observe(get_day(date, index), old, streak[len(rows):len(rows)+len(old)])
        if not found:
            print("Frozen path mismatch", date)
            return
        rows.extend(found)
    out = analyze(rows)
    if not out:
        print("Annual fit failed")
        return
    print(save("swing_bipower", out))


if __name__ == "__main__":
    main()
