"""Walk-forward probability and profit diagnostics for two frozen stop levels."""
from collections import Counter
from itertools import groupby
from math import floor, log, tanh

import numpy as np

from .m1_fixed_clock import read, write
from .m1_retrace_scale import adjusted, interval
from .m1_swing_blend import sigmoid
from .m1_swing_competing import multinomial, softmax
from .m1_swing_duration import stable_fit


SIDES = ("original", "inverse")
CAUSES = (*SIDES, "none")
TASKS = ("first", "direction", "both", "first_delta", "day_delta")
MODELS = ("history", "distance", "pivots")


def inputs(row, model):
    levels = row["levels"]
    x = [1., *levels["volatility"]]
    if model == "pivots":
        for key in SIDES:
            point = levels[key]
            x.extend([int(point["state"] != "missing"), int(point["state"] == "passed"),
                      int(point["state"] == "between"), tanh(point.get("margin", 0)/levels["unit"])])
    return x


def target(row, task):
    if task == "first":
        if row["first"] not in CAUSES:
            return None
        return [int(row["first"] == key) for key in CAUSES]
    if task == "direction":
        return int(row["first"] == "original") if row["first"] in SIDES else None
    if task == "both":
        return row["both"]
    return row[task]/100  # dollars


def predict(rows):
    """Predict all dates before scoring any conditional subset of the test year."""
    years = np.array([int(r["date"][:4]) for r in rows])
    matrices = {m: np.asarray([inputs(r, m) for r in rows]) for m in MODELS[1:]}
    fits = {}
    for r in rows:
        r["predictions"] = {}
    for year in sorted(set(years[years >= 2020].tolist())):
        fits[year] = {}
        test = np.flatnonzero(years == year)
        for task in TASKS:
            train = [i for i in np.flatnonzero(years < year) if target(rows[i], task) is not None]
            y = np.asarray([target(rows[i], task) for i in train], dtype=float)
            params = dict(n=len(train), through=rows[train[-1]]["date"], history=y.mean(axis=0).tolist())
            for i in test:
                rows[i]["predictions"][task] = dict(history=params["history"])
            for mode, matrix in matrices.items():
                x = matrix[train]
                if task == "first":
                    beta = multinomial(x, y)
                    if beta is None:
                        return None
                    pred = softmax(matrix[test], beta)
                elif task in ("direction", "both"):
                    beta = stable_fit(x, y)
                    if beta is None:
                        return None
                    pred = sigmoid(matrix[test]@beta)
                else:
                    penalty = 20*np.eye(x.shape[1])
                    penalty[0, 0] = 0
                    beta = np.linalg.solve(x.T@x+penalty, x.T@y)
                    pred = matrix[test]@beta
                params[mode] = beta.tolist()
                for i, p in zip(test, pred.tolist(), strict=True):
                    rows[i]["predictions"][task][mode] = p
            fits[year][task] = params
    return fits


def intervals(dates, stats, statistic, width=7):
    """Each block is sampled as a unit. Preserve pairing and unequal block sizes."""
    blocks = [stats[list(g)].sum(axis=0) for _, g in groupby(
        range(len(dates)), key=lambda i: dates[i][:width])]
    n = len(blocks)
    index = np.random.default_rng(20261230).integers(n, size=(5000, n))
    values = statistic(np.asarray(blocks)[index].sum(axis=1).T)
    valid = values[np.isfinite(values)]
    return np.quantile(valid, [.025, .975]).tolist() if len(valid) else None


def score(rows, task, bootstrap):
    any_hit = task == "any"
    if any_hit:
        task = "first"
    sample = [r for r in rows if target(r, task) is not None]
    y = np.array([target(r, task) for r in sample], dtype=float)
    p = np.array([[r["predictions"][task][m] for m in MODELS] for r in sample])
    losses = (p-y[:, None])**2
    if any_hit:
        # Brier error for a hit is identical to the error for its complement.
        losses = losses[:, :, CAUSES.index("none")]
    elif task == "first":
        losses = losses.sum(axis=2)
    transform = np.sqrt if task.endswith("delta") else np.asarray
    values = transform(losses.mean(axis=0))
    result = dict(n=len(sample), scores=dict(zip(MODELS, values.tolist())))
    if bootstrap:
        dates = [r["date"] for r in sample]
        stats = np.column_stack((np.ones(len(y)), losses))
        def difference(t):
            n, _, basic, full = t
            return transform(full/n)-transform(basic/n)
        result.update(month=intervals(dates, stats, difference),
                      year=intervals(dates, stats, difference, 4),
                      distance_history=intervals(dates, stats, lambda t:
                          transform(t[2]/t[0])-transform(t[1]/t[0])))
    return result


def reversal_contrast(rows):
    """Exploratory standardization, using the earlier 1.25-fold distance bins."""
    months = sorted({r["date"][:7] for r in rows})
    cells, samples = {}, []
    for row in rows:
        if row["both"] is None:
            continue
        levels, key = row["levels"], row["first"]
        state = levels[key]["state"]
        if state not in ("between", "far"):
            continue
        bucket = floor(log(levels["radius"]/levels["unit"], 1.25))
        cell = row["date"][:4], key, row["side"], bucket
        samples.append((months.index(row["date"][:7]), cells.setdefault(cell, len(cells)),
                        0 if state == "between" else 2, int(row["both"])))
    if not cells:
        return None
    n = len(months)
    counts = np.zeros((n, len(cells), 4))
    for i, j, k, y in samples:
        counts[i, j, k:k+2] += [y, 1]
    totals = counts.sum(axis=0)
    shared = totals[(totals[:, 1] > 0) & (totals[:, 3] > 0)]
    if not len(shared):
        return None
    draws = np.random.default_rng(20261230).multinomial(n, np.full(n, 1/n), 5000)
    sims = (draws@counts.reshape(n, -1)).reshape(-1, len(cells), 4)
    return dict(shared=shared.sum(axis=0).tolist(), strata=len(shared),
                raw=float(adjusted(totals.sum(axis=0, keepdims=True))),
                raw_interval=interval(adjusted(sims.sum(axis=1, keepdims=True))),
                adjusted=float(adjusted(totals)), interval=interval(adjusted(sims)))


def describe(rows):
    """Direct barrier contrasts. 'between' means the pivot lies strictly on the way."""
    decided = [r for r in rows if r["first"] in SIDES]
    known = [r for r in decided if r["both"] is not None]
    result = dict(n=len(rows), first=Counter(r["first"] for r in rows),
                  unknown_second=len(decided)-len(known), both=sum(r["both"] for r in known),
                  positions={k: Counter(r["levels"][k]["state"] for r in rows) for k in SIDES})
    def stats(group):
        return dict(n=len(group), known=sum(r["both"] is not None for r in group),
                    both=sum(r["both"] is True for r in group),
                    retries=sum(r["retry"] is not None for r in group),
                    retry_net=sum(r["retry_net"] for r in group),
                    mirror_retry_net=sum(r["mirror_retry_net"] for r in group),
                    first_delta=sum(r["first_delta"] for r in group),
                    day_delta=sum(r["day_delta"] for r in group),
                    better=sum(r["day_delta"] > 0 for r in group))
    result["by_first"] = {s: stats([r for r in rows if r["first"] == s])
                          for s in (*CAUSES, "same", "gap")}
    result["by_touch"] = {s: stats([r for r in decided if r["levels"][r["first"]]["state"] == s])
                          for s in ("between", "far", "passed", "at", "missing")}
    result["by_path"] = {s+"_"+str(b): stats([r for r in known if r["first"] == s and r["both"] == b])
                         for s in SIDES for b in (False, True)}
    result["timing"] = {key: stats([r for r in known if r.get("timing") == key])
                        for key in ("no_retry", "before", "entry_bar", "later")}
    result["relative_distance"] = {}
    for lo, hi in ((0, 2), (2, 3), (3, float("inf"))):
        group = [r for r in rows if lo <= r["levels"]["radius"]/r["levels"]["unit"] < hi]
        result["relative_distance"][lo] = dict(stats(group), first=Counter(r["first"] for r in group))
    result["one_between"] = {}
    for side, other in (SIDES, SIDES[::-1]):
        group = [r for r in rows if r["levels"][side]["state"] == "between"
                 and r["levels"][other]["state"] == "far"]
        result["one_between"][side] = dict(n=len(group), first=Counter(r["first"] for r in group))
    return result


def compare(rows):
    result = describe(rows)
    result["scores"] = {t: score(rows, t, True) for t in (*TASKS, "any")}
    result["contrast"] = reversal_contrast(rows)
    contrast = [r for r in rows if r["first"] in SIDES and
                {r["levels"][s]["state"] for s in SIDES} == {"between", "far"}]
    if contrast:
        hit = np.array([r["levels"][r["first"]]["state"] == "between" for r in contrast])
        stats = np.column_stack((hit, np.ones(len(hit))))
        result["between_first"] = dict(hits=int(hit.sum()), n=len(hit),
            month=intervals([r["date"] for r in contrast], stats, lambda t: t[0]/t[1]))
    return result


def run():
    early, main = (read("stop_pair_"+p) for p in ("early", "main"))
    rows = early+main
    if [r["date"] for r in rows] != sorted({r["date"] for r in rows}):
        return None
    if any(r["first_delta"]+r["mirror_retry_net"]-r["retry_net"] != r["day_delta"] for r in rows):
        return None
    fits = predict(rows)
    if not fits:
        return None
    years = {}
    for year, g in groupby(main, lambda r: r["date"][:4]):
        sample = list(g)
        years[year] = dict(describe(sample), scores={t: score(sample, t, False)
                                                     for t in (*TASKS, "any")})
    results = dict(early=describe(early), main=compare(main), years=years, fits=fits,
                   through_2024=compare([r for r in main if r["date"] < "2025"]),
                   last_two=compare([r for r in main if r["date"] >= "2025"]))
    write("stop_pair_predictions", {r["date"]: r["predictions"] for r in main})
    return write("stop_pair_scores", results)


if __name__ == "__main__":
    print(run())
