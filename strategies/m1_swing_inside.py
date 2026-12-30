"""Does a smaller reversal inside a price confirmation forecast a large extension?"""
import json
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np

from .m1_directional import changes
from .m1_market import ROOT, get_day, quote_index, save
from .m1_swing_blend import fit, report, sigmoid
from .m1_swing_streak import outcome


PANELS = {"side": ("side",),
          "averages": ("side", "h1", "h4"),
          "context": ("side", "h1", "h4", "efficiency", "first", "one", "many")}
REFERENCE = PANELS["averages"]+("first",)
MODELS = {**PANELS, **{k+"_retest": v+("retest",) for k, v in PANELS.items()},
          "reference": REFERENCE, "efficiency": REFERENCE+("efficiency",),
          "streak": REFERENCE+("one", "many")}
PAIRS = {**{k: (k, k+"_retest") for k in PANELS},
         "efficiency_only": ("reference", "efficiency"),
         "streak_only": ("reference", "streak"),
         "add_efficiency": ("streak", "context"),
         "add_streak": ("efficiency", "context")}


def inside(path, side, unit):
    """The last close is the first full-unit confirmation from path[0]."""
    if len(path) < 2 or side not in (-1, 1) or unit <= 0:
        return None
    half = (unit+1)//2
    move = side*(path-path[0])
    travel = int(np.abs(np.diff(path)).sum())
    if move[-1] < unit or move.min() < 0 or move[:-1].max() >= unit:
        return None
    result = dict(kind="jump" if len(path) == 2 else "other", travel=travel,
                  efficiency=int(move[-1])/travel)
    for pivot, turn, direction in changes(path, half):
        if direction == -side:
            reclaim = np.flatnonzero(move[turn+1:] > move[pivot])
            if move[pivot] < half or not reclaim.size:
                return None
            result.update(kind="retest", peak=int(pivot), turn=int(turn),
                          reclaim=turn+1+int(reclaim[0]))
            break
    return result


def observe(day, frozen):
    """Use frozen context, independently check each signal window and future label."""
    q, end, unit = day.q, day.cutoff, frozen[0]["unit"]
    edges = [0, *(np.flatnonzero(np.diff(day.times[:end]) != 1)+1).tolist(), end]
    rows = []
    for a, z in zip(edges, edges[1:]):
        close = q.close[a:z]
        for pivot, b, side in changes(close, unit):
            if len(rows) >= len(frozen):
                return None
            r = frozen[len(rows)]
            if (r["bar"], r["side"], r["unit"]) != (q.stamps[a+b], side, unit):
                return None
            path = close[pivot:b+1]
            info = inside(path, side, unit)
            if not info or int(side*(path[-1]-path[0])) != r["before"]:
                return None
            # Before the first full crossing any half-unit drawdown must be
            # followed by a strict reclaim. Verify without the small-turn iterator.
            signed = side*path
            draw = int((np.maximum.accumulate(signed)-signed).max())
            if (2*draw >= unit) != (info["kind"] == "retest"):
                return None
            result = outcome(q.op[:z], q.close[:z], q.high[:z], q.low[:z],
                             a+b, side, unit, "gap" if z < end else "cutoff")
            if any(r[k] != v for k, v in result.items()):
                return None
            x = {k: r["features"][k] for k in PANELS["context"] if k != "efficiency"}
            x.update(efficiency=info["efficiency"], retest=int(info["kind"] == "retest"))
            for key in ("peak", "turn", "reclaim"):
                if key in info:
                    info[key] = q.stamps[a+pivot+info[key]]
            rows.append(dict(bar=r["bar"], pivot=q.stamps[a+pivot], side=side, unit=unit,
                             daily_first=not rows, group=r["group"], before=r["before"],
                             draw=draw, features=x, large=r["large"], end=r["end"], **info))
    return rows if len(rows) == len(frozen) else None


def predict(rows):
    years = np.array([int(r["bar"][:4]) for r in rows])
    y = np.array([r["large"] for r in rows], dtype=float)
    for r in rows:
        r["p"] = {}
    for name, keys in MODELS.items():
        x = np.array([[1, *(r["features"][k] for k in keys)] for r in rows], dtype=float)
        for year in sorted(set(years[years >= 2020])):
            train = (years < year) & np.isfinite(y)
            test = np.flatnonzero(years == year)
            if len(np.unique(y[train])) < 2:
                return False
            beta = fit(x[train], y[train])
            if beta is None:
                return False
            for i, v in zip(test, sigmoid(x[test]@beta)):
                rows[i]["p"][name] = float(v)
    return True


def groups(rows):
    out = {}
    for kind in ("retest", "other", "jump", "without"):
        part = [r for r in rows if (r["kind"] != "retest" if kind == "without" else r["kind"] == kind)]
        n = sum(r["large"] is not None for r in part)
        out[kind] = dict(total=len(part), known=n, ends=Counter(r["end"] for r in part),
                         efficiency=float(np.median([r["efficiency"] for r in part])) if part else None)
    return out


def paired(rows):
    """Keep the full calendar, including months without any retests."""
    months = defaultdict(lambda: np.zeros(5+len(PAIRS)))
    for r in rows:
        a = months[r["bar"][:7]]
        y, p = r["large"], r["p"]
        if y is None:
            continue
        j = 0 if r["kind"] == "retest" else 2
        a[j:j+2] += [y, 1]
        a[4] += 1
        for j, (base, extra) in enumerate(PAIRS.values(), 5):
            a[j] += (p[extra]-y)**2-(p[base]-y)**2
    n = len(months)
    if not n:
        return dict(months=0, rate_samples=0)
    samples = np.random.default_rng(20261229).multinomial(n, np.full(n, 1/n), size=10000)
    totals = samples@np.array(list(months.values()))
    ok = totals[(totals[:, 1] > 0) & (totals[:, 3] > 0)]
    valid = totals[totals[:, 4] > 0]
    out = dict(months=n, rate_samples=len(ok))
    if len(ok):
        delta = 100*(ok[:, 0]/ok[:, 1]-ok[:, 2]/ok[:, 3])
        out["rate_pp"] = np.quantile(delta, [.025, .975]).tolist()
    if len(valid):
        for j, name in enumerate(PAIRS, 5):
            out[name] = np.quantile(valid[:, j]/valid[:, 4], [.025, .975]).tolist()
    return out


def overlap(rows):
    """Standardize controls to the retest mix within common strata, without trading."""
    cells = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        if r["large"] is None:
            continue
        f = r["features"]
        key = (r["bar"][:4], r["side"], f["h1"], f["h4"], 20*r["before"]//r["travel"])
        counts = cells[key]
        i = 0 if r["kind"] == "retest" else 2
        counts[i] += int(r["large"])
        counts[i+1] += 1
    common = [v for v in cells.values() if v[1] and v[3]]
    return dict(cells=len(common), hits=sum(a for a, _, _, _ in common),
                exposed=sum(b for _, b, _, _ in common), controls=sum(d for _, _, _, d in common),
                expected=sum(b*c/d for _, b, c, d in common))


def describe(rows):
    return dict(groups=groups(rows), scores=report(rows),
                sides={s: groups([r for r in rows if r["side"] == s]) for s in (-1, 1)})


def summarize(rows):
    current = [r for r in rows if r["bar"] >= "2020"]
    years = {y: describe(list(g)) for y, g in groupby(rows, key=lambda r: r["bar"][:4])}
    return dict(early=describe([r for r in rows if r["bar"] < "2020"]), main=describe(current),
                years=years, intervals=paired(current), overlap=overlap(current))


def diagnostics(rows):
    """Exploratory splits of the same forecasts. No refitting after group selection."""
    current = [r for r in rows if r["bar"] >= "2020"]
    bands = defaultdict(list)
    alignments = defaultdict(list)
    for r in current:
        bands[min(4, 5*r["before"]//r["travel"])].append(r)
        f = r["features"]
        alignments[f"{f['h1']},{f['h4']}"].append(r)
    subsets = {"multi_step": [r for r in current if r["kind"] != "jump"],
               "up": [r for r in current if r["side"] == 1],
               "down": [r for r in current if r["side"] == -1]}
    return dict(efficiency_fifths={k: report(v) for k, v in bands.items()},
                alignment={k: groups(v) for k, v in alignments.items()},
                checks={k: dict(scores=report(v), intervals=paired(v)) for k, v in subsets.items()})


def main():
    frozen = json.loads((ROOT/"swing_streak.json").read_text(encoding="utf-8"))["rows"]
    index, rows = quote_index(), []
    for date, batch in groupby(frozen, key=lambda r: r["bar"][:10]):
        found = observe(get_day(date, index), list(batch))
        if not found:
            print("Frozen event mismatch", date)
            return
        rows.extend(found)
    if not rows or not predict(rows):
        print("No events or failed annual fit")
        return
    print(save("swing_inside", dict(all=summarize(rows),
                                   first=summarize([r for r in rows if r["daily_first"]]),
                                   diagnostics=diagnostics(rows), rows=rows)))


if __name__ == "__main__":
    main()
