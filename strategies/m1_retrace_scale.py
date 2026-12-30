"""Does yesterday's range help after removing it from the swing threshold?"""
import json
from collections import Counter, deque
from math import floor, log, tanh

import numpy as np

from .m1_directional import threshold
from .m1_market import ROOT, get_day, quote_index, save
from .m1_range_memory import profile
from .m1_setup import span
from .m1_swing_blend import fit, sigmoid
from .m1_swing_context import completed
from .m1_swing_retrace import inputs, observe, setups
from .m1_swing_streak import observe as swings


BASE = ("side", "scale", "extension", "h1", "h4")
FULL = BASE+("trend", "prior", "box")
MODELS = {"base": BASE, "base_day": BASE+("wide",), "full": FULL, "full_day": FULL+("wide",)}
LABEL = {"recover": 1, "extend": 0}


def scales(history):
    widths = [r["width"] for r in history]
    return {"original": threshold(widths[-20:]), "excluded": threshold(widths[-21:-1])}


def replay(day, averages, prior, unit):
    signals = list(swings(day, averages, prior, unit))
    if not signals:
        return []
    if any(s is None for s in signals):
        return None
    events = observe(day, signals)
    if events is None:
        return None
    # Reconstruct the setup without any observations after the reversal close.
    for r in events:
        stop = day.q.stamps.index(r["bar"])+1
        a = stop-1-r["b"]
        prefix = list(setups(day.q.op[a:stop], day.q.close[a:stop], day.times[a:stop], unit))
        if not prefix or any(r[k] != v for k, v in prefix[-1].items()):
            return None
        r.update(previous_gap=prior["previous_gap"], previous=prior["previous"],
                 reference=prior["previous_ref"])
    return events


def collect(days):
    history = deque(maxlen=21)
    past = {60: [], 240: []}
    rows = {"original": [], "excluded": []}
    calendar = []
    for day in days:
        averages = []
        for width in past:
            ma, past[width] = completed(day.times, day.q.close, width, past[width])
            averages.append(ma)
        if not 0 < day.cutoff < len(day.times):
            continue
        if day.date >= "2017" and len(history) == 21:
            prior = profile(day.date, history)
            units = scales(history)
            calendar.append(dict(**prior, **units))
            for name, unit in units.items():
                events = replay(day, averages, prior, unit)
                if events is None:
                    print("Event verification failed", day.date, name)
                    return None
                rows[name].extend(events)
        gap = bool(np.any(np.diff(day.times[:day.cutoff+1]) != 1))
        history.append(dict(width=span(day), gap=gap))
    return rows, calendar


def forecast(rows, models=MODELS):
    years = np.array([int(r["bar"][:4]) for r in rows])
    y = np.array([LABEL.get(r["end"], np.nan) for r in rows])
    features = [dict(inputs(r), wide=int(r["band"] == "large"),
                     scale=tanh(log(r["unit"]/100))) for r in rows]
    for name, keys in models.items():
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
                rows[i].setdefault("scores", {})[name] = float(p)
    return True


def overlap(original, excluded):
    # Same decision instant and direction. A slightly shifted launch is reported separately.
    old, new = ({(r["bar"], r["side"]): r for r in group} for group in (original, excluded))
    common = old.keys() & new.keys()
    return dict(common=len(common), removed=len(old)-len(common), added=len(new)-len(common),
                same_launch=sum(old[k]["launch"] == new[k]["launch"] for k in common),
                changed_end=sum(old[k]["end"] != new[k]["end"] for k in common))


def stratum(r):
    # Fixed geometric bins, within-bin ratio below 1.25 for both price scales.
    return (r["side"], floor(log(r["unit"]/100, 1.25)),
            floor(log(r["extension"]/(4*r["unit"]), 1.25)))


def adjusted(counts):
    """Standardize both groups to the same mix of overlapping strata."""
    a, n, b, m = np.moveaxis(counts, -1, 0)
    w = np.divide(n*m, n+m, out=np.zeros_like(n, dtype=float), where=n+m > 0)
    diff = a/np.maximum(1, n)-b/np.maximum(1, m)
    total = w.sum(axis=-1)
    return np.divide(100*(w*diff).sum(axis=-1), total,
                     out=np.full_like(total, np.nan, dtype=float), where=total > 0)


def interval(values):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [.025, .975]).tolist() if len(finite) else None


def compare(rows):
    months = sorted({r["bar"][:7] for r in rows})
    cells = sorted({stratum(r) for r in rows})
    n = len(months)
    counts = np.zeros((n, len(cells), 4))
    errors = np.zeros((n, len(MODELS)))
    ends = Counter()
    for r in rows:
        wide = r["band"] == "large"
        ends[("large_" if wide else "other_")+r["end"]] += 1
        if r["end"] not in LABEL:
            continue
        i, j = months.index(r["bar"][:7]), cells.index(stratum(r))
        k, y = (0 if wide else 2), LABEL[r["end"]]
        counts[i, j, k:k+2] += [y, 1]
        errors[i] += [(r["scores"][key]-y)**2 for key in MODELS]
    totals = counts.sum(axis=0)
    shared = (totals[:, 1] > 0) & (totals[:, 3] > 0)
    size = counts[:, :, [1, 3]].sum(axis=(1, 2))
    out = dict(ends=ends, shared=totals[shared].sum(axis=0).tolist(), months=n)
    if not size.sum():
        return out
    out["brier"] = dict(zip(MODELS, (errors.sum(axis=0)/size.sum()).tolist()))
    raw, matched = adjusted(totals.sum(axis=0, keepdims=True)), adjusted(totals)
    out["raw_pp"] = float(raw) if np.isfinite(raw) else None
    out["matched_pp"] = float(matched) if np.isfinite(matched) else None
    draws = np.random.default_rng(20261229).multinomial(n, np.full(n, 1/n), 10000)
    sims = (draws@counts.reshape(n, -1)).reshape(-1, len(cells), 4)
    out["matched_interval"] = interval(adjusted(sims))
    out["raw_interval"] = interval(adjusted(sims.sum(axis=1, keepdims=True)))
    denominators = draws@size
    ok = denominators > 0
    for i, name in [(0, "base"), (2, "full")]:
        out[name+"_delta"] = interval((draws[ok]@(errors[:, i+1]-errors[:, i]))/denominators[ok])
    return out


def yearly(rows):
    out = {}
    for year in sorted({r["bar"][:4] for r in rows}):
        subset = [r for r in rows if r["bar"].startswith(year) and r["end"] in LABEL]
        groups = [[LABEL[r["end"]] for r in subset if (r["band"] == "large") == wide]
                  for wide in (True, False)]
        out[year] = dict(groups=[[sum(g), len(g)] for g in groups],
                         brier={k: float(np.mean([(r["scores"][k]-LABEL[r["end"]])**2
                                                  for r in subset])) for k in MODELS} if subset else {})
    return out


def main():
    index = quote_index()
    result = collect(get_day(d, index) for d in sorted(index) if "2016-10-01" <= d <= "2026-12-23")
    if result is None:
        return
    rows, calendar = result
    prior = json.loads((ROOT/"swing_retrace.json").read_text(encoding="utf-8"))["rows"]
    if len(prior) != len(rows["original"]) or any(
            r[k] != v for r, old in zip(rows["original"], prior) for k, v in old.items() if k != "p"):
        print("Original reconstruction differs from swing_retrace")
        return
    report = {}
    for name, group in rows.items():
        for clean in (False, True):
            subset = [dict(r) for r in group if not clean or not r["previous_gap"]]
            if not forecast(subset):
                print("Forecast failed", name, clean)
                return
            scores = {r["bar"]: r["scores"] for r in subset if "scores" in r}
            for r in group:
                r["clean" if clean else "all"] = scores.get(r["bar"])
            main_rows = [r for r in subset if r["bar"] >= "2020"]
            for first in (False, True):
                sample = [r for r in main_rows if not first or r["first"]]
                key = name+("_clean" if clean else "")+("_first" if first else "")
                report[key] = dict(**compare(sample), years=yearly(sample))
    counts = {label: overlap(*[[r for r in group if (r["bar"] >= "2020") == current]
                               for group in rows.values()])
              for label, current in (("early", False), ("main", True))}
    print(save("retrace_scale", dict(report=report, overlap=counts, calendar=calendar, rows=rows)))
    print(counts)


if __name__ == "__main__":
    main()
