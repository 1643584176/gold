"""Walk-forward second-entry diagnostics. No portfolio decisions are made here."""
from collections import Counter, defaultdict
from itertools import groupby
from math import asinh, floor, log, tanh

import numpy as np

from .m1_fixed_clock import read, write
from .m1_retrace_scale import adjusted, interval
from .m1_stop_pair_scores import intervals
from .m1_swing_blend import sigmoid
from .m1_swing_competing import multinomial, softmax
from .m1_swing_duration import stable_fit


CAUSES = ("wall", "stop", "cutoff")
MODELS = ("history", "distance", "path")
CASH = ("second", "rest")
TASKS = ("race", "second_cover", "cover", *CASH)


def inputs(r, model):
    u = r["unit"]
    x = [1., asinh(r["wall_distance"]/u), asinh(r["stop_distance"]/u)]
    if model == "path":
        t = r["move"]
        x.extend([float(t["confirmed"]), t["last_direction"], asinh(t["progress"]/u),
                  tanh(t["giveback"]/u), tanh(t["drawdown"]/u), t["efficiency"]])
    return x


def label(r, task):
    if task == "race":
        return [int(r["cause"] == c) for c in CAUSES] if r["cause"] in CAUSES else None
    return r[task]/100 if task in CASH else float(r[task])


def fit_predict(task, x, y, test):
    if task == "race":
        beta = multinomial(x, y)
        if beta is not None:
            return beta, softmax(test, beta)
    elif task in CASH:
        penalty = np.eye(x.shape[1])*20
        penalty[0, 0] = 0
        beta = np.linalg.solve(x.T@x+penalty, x.T@y)
        return beta, test@beta
    else:
        beta = stable_fit(x, y)
        if beta is not None:
            return beta, sigmoid(test@beta)
    return None


def forecast(rows):
    years = np.array([int(r["date"][:4]) for r in rows])
    x = {m: np.asarray([inputs(r, m) for r in rows]) for m in MODELS[1:]}
    fits = {}
    for year in sorted(set(years[years >= 2020].tolist())):
        test = np.flatnonzero(years == year)
        fits[year] = {}
        for i in test:
            rows[i]["predictions"] = {}
        for task in TASKS:
            train = [i for i in np.flatnonzero(years < year) if label(rows[i], task) is not None]
            y = np.asarray([label(rows[i], task) for i in train], dtype=float)
            params = dict(n=len(train), through=rows[train[-1]]["date"], history=y.mean(axis=0).tolist())
            for i in test:
                rows[i]["predictions"][task] = dict(history=params["history"])
            for model, matrix in x.items():
                fitted = fit_predict(task, matrix[train], y, matrix[test])
                if fitted is None:
                    return None
                beta, pred = fitted
                params[model] = beta.tolist()
                for i, value in zip(test, pred.tolist(), strict=True):
                    rows[i]["predictions"][task][model] = value
            fits[year][task] = params
    return fits


def errors(rows, task, resample):
    key = "race" if task == "wall" else task
    sample = [r for r in rows if label(r, key) is not None]
    y = np.array([label(r, key) for r in sample])
    p = np.array([[r["predictions"][key][m] for m in MODELS] for r in sample])
    loss = (p-y[:, None])**2
    if task == "race":
        loss = loss.sum(axis=2)
    elif task == "wall":
        loss = loss[:, :, CAUSES.index("wall")]
    transform = np.sqrt if task in CASH else np.asarray
    result = dict(n=len(y), scores=dict(zip(MODELS, transform(loss.mean(axis=0)).tolist())))
    if resample:
        dates = [r["date"] for r in sample]
        stats = np.column_stack((np.ones(len(y)), loss))
        def contrast(t):
            return transform(t[3]/t[0])-transform(t[2]/t[0])
        result["month"] = intervals(dates, stats, contrast)
        result["year"] = intervals(dates, stats, contrast, 4)
        result["distance_history"] = intervals(dates, stats, lambda t:
            transform(t[2]/t[0])-transform(t[1]/t[0]))
    return result


def matched(rows, task):
    """Confirmed minus unconfirmed at similar distances, in percentage points."""
    months = sorted({r["date"][:7] for r in rows})
    strata, observations = {}, []
    for r in rows:
        if task == "wall" and r["cause"] not in CAUSES:
            continue
        def band(key):
            d = r[key]
            return floor(log(d/r["unit"], 1.25)) if d > 0 else None
        key = r["date"][:4], r["side"], band("wall_distance"), band("stop_distance")
        y = r["cause"] == "wall" if task == "wall" else r[task]
        observations.append((months.index(r["date"][:7]), strata.setdefault(key, len(strata)),
                             0 if r["move"]["confirmed"] else 2, int(y)))
    n = len(months)
    counts = np.zeros((n, len(strata), 4))
    for i, j, k, y in observations:
        counts[i, j, k:k+2] += [y, 1]
    totals = counts.sum(axis=0)
    shared = (totals[:, 1] > 0) & (totals[:, 3] > 0)
    if not shared.any():
        return None
    draws = np.random.default_rng(20261230).multinomial(n, np.full(n, 1/n), 5000)
    sims = (draws@counts[:, shared].reshape(n, -1)).reshape(len(draws), -1, 4)
    return dict(n=int(shared.sum()), support=totals[shared].sum(axis=0).tolist(),
                raw=totals.sum(axis=0).tolist(), adjusted=float(adjusted(totals)),
                month=interval(adjusted(sims)))


def summary(rows):
    return dict(n=len(rows), second=sum(r["second"] for r in rows), rest=sum(r["rest"] for r in rows),
                third=sum(r.get("third", False) for r in rows),
                second_cover=sum(r.get("second_cover", False) for r in rows),
                cover=sum(r.get("cover", False) for r in rows),
                loss=sum(r["loss"] for r in rows), causes=Counter(r["cause"] for r in rows if "cause" in r))


def coverage(rows):
    """Explain misses without using any of these outcomes as features."""
    return dict(n=len(rows), enough=sum(r["wall_distance"] >= r["required"] for r in rows),
                at_touch=sum(r["wall_mark"] is not None and r["wall_mark"] >= r["loss"]
                             for r in rows),
                at_touch_lost=sum(r["wall_mark"] is not None and r["wall_mark"] >= r["loss"]
                                  and not r["second_cover"] for r in rows),
                ever=sum(bool(r["marked_cover"]) for r in rows),
                lost=sum(bool(r["marked_cover"]) and not r["second_cover"] for r in rows),
                missed=sum(not r["marked_cover"] and not r["second_cover"] for r in rows),
                covered=sum(r["second_cover"] for r in rows))


def actual(rows, trades):
    """Join only after prediction. Check the frozen default ledger's regular fills."""
    fills = defaultdict(list)
    for t in trades:
        if t["ounces"] == 20 and t["entry"][11:16] >= "06:00":
            fills[t["entry"][:10]].append(t)
    events = {}
    for r in rows:
        day = fills[r["date"]]
        if len(day) < 2:
            continue
        first, retry = day[:2]
        if ((first["entry"], first["exit"], first["pnl"]) !=
                (r["first_entry"], r["stopped"], -r["loss"]) or
                (retry["entry"], retry["side"], retry["stop"]) !=
                (r["retry"], r["side"], r["stop"])):
            return None
        second, rest = retry["pnl"], sum(t["pnl"] for t in day[1:])
        events[r["date"]] = dict(r, second=second, rest=rest, third=len(day) > 2,
                                 second_cover=second >= r["loss"], cover=rest >= r["loss"])
    return events


def describe(rows):
    active = [r for r in rows if r["group"] == "open"]
    wall = [r for r in active if r["cause"] == "wall"]
    status = Counter()
    for r in active:
        mark = r["marked_cover"]
        if mark:
            if r["gap"] and r["gap"] <= mark and (not r["wall_bar"] or r["gap"] <= r["wall_bar"]):
                status["gap"] += 1
            elif r["wall_bar"] and r["wall_bar"] <= mark:
                status["touched"] += 1
            else:
                status["open"] += 1
    return dict(all_days=summary(rows),
                first_cover=status,
                coverage=dict(all_days=coverage(active), wall=coverage(wall),
                              near=coverage([r for r in wall if r["wall_distance"] < r["required"]]),
                              far=coverage([r for r in wall if r["wall_distance"] >= r["required"]])),
                groups={g: summary([r for r in rows if r["group"] == g])
                        for g in ("no_retry", "touched", "gap", "open")},
                outcomes={c: summary([r for r in rows if r.get("cause") == c])
                          for c in (*CAUSES, "same", "gap")},
                turn_outcomes={str(b): {c: summary([r for r in active if r["move"]["confirmed"] == b
                                                   and r["cause"] == c])
                                        for c in (*CAUSES, "same", "gap")} for b in (False, True)},
                turns={str(b): summary([r for r in active if r["move"]["confirmed"] == b])
                       for b in (False, True)})


def panel(rows, *, resample=True):
    result = dict(sample=summary(rows), errors={t: errors(rows, t, resample) for t in (*TASKS, "wall")})
    if resample:
        result["matched"] = {t: matched(rows, t) for t in ("wall", "second_cover", "cover")}
    return result


def run():
    early, main = [read("retry_path_"+p) for p in ("early", "main")]
    rows = [r for r in early+main if r["group"] == "open"]
    if [r["date"] for r in rows] != sorted({r["date"] for r in rows}):
        return None
    fits = forecast(rows)
    if not fits:
        return None
    test = [r for r in rows if r["date"] >= "2020"]
    results = dict(early=describe(early), main=describe(main), fits=fits,
                   years={y: panel(list(g), resample=False) for y, g in groupby(test, lambda r: r["date"][:4])})
    for key, group in (("all", test), ("through_2024", [r for r in test if r["date"] < "2025"])):
        top = sorted(group, key=lambda r: -r["rest"])[:5]
        removed = [r["date"] for r in top]
        results[key] = panel(group)
        results[key+"_trimmed"] = dict(panel([r for r in group if r["date"] not in removed]),
                                        removed=removed)
    for period, group in (("early", early), ("main", main)):
        events = actual(group, read("base_"+period+"_trades"))
        if events is None:
            return None
        active = [r for r in events.values() if r["group"] == "open"]
        results[period]["executed"] = dict(all_days=summary(list(events.values())),
                                            open=summary(active),
                                            confirmed=summary([r for r in active if r["move"]["confirmed"]]),
                                            unconfirmed=summary([r for r in active if not r["move"]["confirmed"]]))
    write("retry_predictions", {r["date"]: r["predictions"] for r in test})
    return write("retry_scores", results)


if __name__ == "__main__":
    print(run())
