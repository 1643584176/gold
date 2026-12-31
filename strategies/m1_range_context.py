"""Price-defined M1 events with optional Bollinger context. Direction study only."""
from collections import Counter, defaultdict
from math import sqrt, tanh

import numpy as np

from .m1_bollinger import N, bands
from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_opposite_range import NAME as POSITIONS, matched
from .m1_range_separation import NAME as EVENTS, events, passage
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_swing_blend import sigmoid

NAME = "range_context_recent"
INPUTS = ("location", "tracking", "expansion", "location_expansion")
BASES = ("base", "group", "coverage")


def merge_ranges(spans):
    merged = []
    for a, b in sorted(spans):
        if a >= b:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(b, merged[-1][1])
        else:
            merged.append((a, b))
    return merged


def remaining(day, signals):
    """Snapshot only prices not yet filled by a close at the first anchor.

    Store intervals in the direction of a future fill. Transforming downward
    fills by negating quotes makes both cases increasing in signed price.
    """
    q = day.q
    starts = {e[0] for e in signals}
    ends = {e[2]-1: e for e in signals}
    live = {-1: [], 1: []}
    snapshots = {}
    for j in range(day.cutoff-1):
        if j and day.times[j] != day.times[j-1]+1:
            live = {-1: [], 1: []}
        for side in (-1, 1):
            price = side*int(q.close[j])
            live[side] = [(max(price, a), b) for a, b in live[side] if price < b]
        if j in ends:
            first, _, _, direction, _ = ends[j]
            if direction > 0:
                live[-1].append((-int(q.low[j]), -int(q.high[first])))
            else:
                live[1].append((int(q.high[j]), int(q.low[first])))
        if j in starts:
            snapshots[j] = {s: merge_ranges(live[s]) for s in (-1, 1)}
    return snapshots


def reference_coverage(day, past, event):
    """Independent prefix scan, clipping each old raw price interval before union."""
    i, _, k, side, dist = event
    q = day.q
    left, right = sorted((int(q.close[i]), int(q.close[k-1])))
    extreme = (np.maximum if side > 0 else np.minimum).accumulate(q.close[i::-1])
    intervals = []
    for first, _, opening, direction, _ in reversed(past):
        j = opening-1
        if j > i or direction == side:
            continue
        if day.times[i]-day.times[j] != i-j:
            break
        if side > 0:
            lo, hi = max(q.high[j], extreme[i-j]), q.low[first]
        else:
            lo, hi = q.high[first], min(q.low[j], extreme[i-j])
        start, end = max(left, int(lo)), min(right, int(hi))
        if start < end:
            intervals.extend(((start, 1), (end, -1)))
    total = depth = 0
    last = left
    for x, delta in sorted(intervals):
        if depth:
            total += x-last
        depth += delta
        last = x
    return total


def moments(close):
    sums, outside = bands(close)
    squares = np.cumsum(np.r_[0, close.astype(np.int64)**2])
    variances = np.zeros(len(close), dtype=np.int64)
    if len(close) >= N:
        variances[N-1:] = N*(squares[N:]-squares[:-N])-sums[N-1:]**2
    return sums, variances, outside


def snapshot(day, signal, arrays=None, *, before=False):
    """Independent scalar window sums on a truncated prefix, or rolling integer moments."""
    i, _, k, side, dist = signal
    i, j = (i-1, i) if before else (i, k-1)
    start = i-N+1
    if start < 0 or day.times[j]-day.times[start] != j-start:
        return None
    close = day.q.close
    if arrays is None:
        def point(t):
            window = close[t-N+1:t+1].tolist()
            total = sum(window)
            return total, N*sum(x*x for x in window)-total*total
    else:
        def point(t):
            return int(arrays[0][t]), int(arrays[1][t])
    a, va = point(i)
    b, vb = point(j)
    if min(a, b, va, vb) <= 0:
        return None
    difference = side*(N*int(close[j])-b)
    location = difference/(2*sqrt(vb))
    # The pre-move observation uses no later displacement for normalization.
    tracking = side*(b-a)/(2*sqrt(va) if before else N*dist)
    # BandWidth is 4 * sqrt(v) / sum. The factor 4 cancels in the relative change.
    first, last = sqrt(va)/a, sqrt(vb)/b
    growth = (last-first)/(last+first)
    return dict(location=location, tracking=tracking, expansion=growth,
                outside=bool(difference > 0 and difference**2 > 4*vb),
                middle_start=a/N, middle_end=b/N, half_end=2*sqrt(vb)/N)


def inspect(day, original, positions):
    signals = list(events(day))
    if len(signals) != len(positions) or len(signals) != len(original):
        return None
    frozen, arrays = remaining(day, signals), moments(day.q.close[:day.cutoff])
    result, past = [], []
    previous_end = -1
    for signal, old, current in zip(signals, original, positions, strict=True):
        i, _, k, side, dist = signal
        partial = prefix(day, k)
        if list(events(partial, start=i)) != [signal] or list(signal) != old[:5]:
            return None
        value = snapshot(day, signal, arrays)
        if (value != snapshot(partial, signal)
                or (value and value["outside"] != (arrays[2][k-1] == side))):
            return None
        prior = snapshot(day, signal, arrays, before=True)
        if prior != snapshot(prefix(day, i+1), signal, before=True):
            return None
        begin = side*int(day.q.close[i])
        amount = sum(max(0, min(b, begin+dist)-max(a, begin)) for a, b in frozen[i][side])
        if not 0 <= amount <= dist or amount != reference_coverage(partial, past, signal):
            return None
        past.append(signal)
        end, outcome = passage(day, k, dist)
        keep = k > previous_end
        if keep:
            previous_end = end
        if (old[5:] != [end, outcome, keep] or
                [current[t] for t in ("k", "side", "distance", "result", "separate")] !=
                [k, side, dist, side*outcome, keep]):
            return None
        state = "none" if amount == 0 else "full" if amount == dist else "partial"
        result.append(dict(k=k, side=side, distance=dist, result=side*outcome, separate=keep,
                           group=current["state"], state=state, covered=amount, band=value, before=prior))
    return result


def features(band):
    """No categorical trading gates. All four real-valued inputs are bounded."""
    z, drift, width = (band[key] for key in INPUTS[:3])
    return (tanh(z), tanh(drift), width, tanh(z)*width)


def priors(train, rows):
    """Same hierarchical estimates as the opposite-range study, fitted on 2025 only."""
    count, hit = Counter(), Counter()
    for r in train:
        if not r["result"]:
            continue
        key = (r["side"], r["distance"]//100)
        for name in (key[:1], key, (*key, "group", r["group"]), (*key, "coverage", r["state"])):
            count[name] += 1
            hit[name] += int(r["result"] > 0)

    def shrink(key, parent):
        return (hit[key]+20*parent)/(count[key]+20)

    values = []
    for r in rows:
        key = (r["side"], r["distance"]//100)
        if not count[key[:1]]:
            return None
        base = shrink(key, hit[key[:1]]/count[key[:1]])
        values.append((base, shrink((*key, "group", r["group"]), base),
                       shrink((*key, "coverage", r["state"]), base)))
    return np.array(values)


def adjust(x, p, y):
    """Learn a bounded-input correction with the price model held fixed."""
    penalty = np.eye(x.shape[1])*20
    offset = np.log(p/(1-p))
    beta = np.zeros(x.shape[1])
    for _ in range(25):
        est = sigmoid(offset+x@beta)
        scale = x.T@((est*(1-est))[:, None]*x)+penalty
        step = np.linalg.solve(scale, x.T@(y-est)-penalty@beta)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            return beta
    return None


def design(rows, keys):
    return np.array([
        [v for key in keys for v in features(r[key])] for r in rows
    ])


def predict(train, test, *, joint_only=False):
    """No test outcomes enter estimation. Missing band history keeps the old estimate."""
    ps = priors(train, train+test)
    if not train or ps is None or not np.all((ps > 0) & (ps < 1)):
        return None
    train_p, test_p = ps[:len(train)], ps[len(train):]
    weights, centers = {}, {}
    predictions = {mode: test_p[:, col] for col, mode in enumerate(BASES)}
    for label, keys in (("position", ("band",)), ("bands", ("band",)),
                        ("before", ("before",)), ("joint", ("before", "band"))):
        if joint_only and label != "joint":
            continue
        def available(r):
            return all(r[key] is not None for key in keys)

        known = [i for i, r in enumerate(train) if r["result"] and available(r)]
        active = [i for i, r in enumerate(test) if available(r)]
        if not known:
            return None
        size = 1 if label == "position" else len(INPUTS)*len(keys)
        raw = design([train[i] for i in known], keys)[:, :size]
        center = raw.mean(axis=0)
        centers[label] = center.tolist()
        target = np.array([int(train[i]["result"] > 0) for i in known])
        if active:
            z = design([test[i] for i in active], keys)[:, :size]-center
        for col, model in enumerate(BASES):
            if joint_only and model != "base":
                continue
            old = predictions[model]
            beta = adjust(raw-center, train_p[known, col], target)
            if beta is None:
                return None
            key = model+"_"+label
            updated = old.copy()
            if active:
                updated[active] = sigmoid(np.log(old[active]/(1-old[active]))+z@beta)
            predictions[key] = updated
            weights[key] = beta.tolist()
    return dict(center=centers, weights=weights), predictions


def walk_forward(train, test, months):
    """Expand the training set at month boundaries. Only the joint correction is retested."""
    history = list(train)
    weights = {}
    output = {key: np.empty(len(test)) for key in ("base", "base_joint")}
    for month in sorted(set(months)):
        ids = np.flatnonzero(months == month)
        batch = [test[i] for i in ids]
        trial = predict(history, batch, joint_only=True)
        if not trial:
            return None
        parameters, estimates = trial
        weights[month] = dict(history=len(history), parameters=parameters)
        for key in output:
            output[key][ids] = estimates[key]
        history.extend(batch)
    scores = compare(output, [r["result"] for r in test], months, [r["distance"] for r in test])
    return dict(weights=weights, reports=scores)


def compare(predictions, truth, months, distance):
    """Positive fixes and negative changes are counted on identical resolved events."""
    y = np.asarray(truth)
    distance = np.asarray(distance)
    success = (y > 0).astype(float)
    reports = {}
    for name, p in predictions.items():
        old = predictions[name.split("_")[0]]
        err = (p-success)**2
        good, ref = (p-.5)*y > 0, (old-.5)*y > 0
        def report(mask):
            valid = mask & (y != 0)
            # Weight by the symmetric threshold known at the event, never a later extreme.
            return dict(resolved=int(valid.sum()), pending=int((mask & (y == 0)).sum()),
                        correct=int(good[valid].sum()), ties=int((p[valid] == .5).sum()),
                        fixed=int((good[valid] & ~ref[valid]).sum()),
                        spoiled=int((ref[valid] & ~good[valid]).sum()),
                        distance=int(distance[valid].sum()), right_distance=int(distance[valid & good].sum()),
                        fixed_distance=int(distance[valid & good & ~ref].sum()),
                        spoiled_distance=int(distance[valid & ~good & ref].sum()),
                        brier=float(err[valid].mean()) if valid.any() else None)
        reports[name] = dict(total=report(np.ones(len(y), dtype=bool)),
                             months={m: report(months == m) for m in sorted(set(months))})
    return reports


def describe(dates):
    groups, pairs = defaultdict(Counter), defaultdict(Counter)
    for rows in dates.values():
        for r in rows:
            band = r["band"]
            tag = ("unavailable" if not band else
                   "outside" if band["outside"] else "inner" if band["location"] > 0 else "other")
            tags = ["all", "coverage_"+r["state"], tag]
            if band:
                tags.append("wider" if band["expansion"] > 0 else "not_wider")
                tags.append("tracking" if band["tracking"] > 0 else "not_tracking")
            for key in tags:
                groups[key]["count"] += 1
                groups[key][{1: "same", -1: "reverse", 0: "unresolved"}[r["result"]]] += 1
        for state in ("partial", "full"):
            for a, b in matched(rows, state, "none", 100):
                c = pairs[state]
                c["pairs"] += 1
                if a["result"] and b["result"]:
                    c["resolved"] += 1
                    c["left"] += int(a["result"] > 0)
                    c["right"] += int(b["result"] > 0)
    return dict(groups=groups, pairs=pairs)


def study(evidence, reference, separate=True):
    years = {year: {d: [r for r in values if not separate or r["separate"]]
                    for d, values in evidence.items() if d.startswith(year)}
             for year in ("2025", "2026")}
    train = [r for group in years["2025"].values() for r in group]
    test = [r for group in years["2026"].values() for r in group]
    months = np.array([d[:7] for d, rows in years["2026"].items() for r in rows])
    fit = predict(train, test)
    if fit is None:
        return None
    parameters, estimates = fit
    reports = compare(estimates, [r["result"] for r in test], months, [r["distance"] for r in test])
    for model in ("base", "group"):
        stats = reports[model]["total"]
        if (abs(stats["brier"]-reference["brier"][model]) > 1e-12 or
                stats["correct"] != reference["total"][model+"_correct"] or
                stats["resolved"] != reference["total"]["resolved"]):
            return None
    for name, report in reports.items():
        state = report["total"]
        ref = reports[name.split("_")[0]]
        lower = sum(m["brier"] < ref["months"][d]["brier"] for d, m in report["months"].items())
        print(name, state["correct"], state["fixed"], state["spoiled"], state["ties"],
              round(state["brier"], 7), lower, flush=True)
    result = dict(parameters=parameters, reports=reports,
                  annual={year: describe(batch) for year, batch in years.items()})
    if separate:
        walk = walk_forward(train, test, months)
        if (not walk or walk["weights"]["2026-01"]["parameters"]["weights"]["base_joint"]
                != parameters["weights"]["base_joint"]):
            return None
        for mode, scores in walk["reports"].items():
            if scores["months"]["2026-01"] != reports[mode]["months"]["2026-01"]:
                return None
            print("Monthly", mode, scores["total"], flush=True)
        result["monthly"] = walk
    return result


def run():
    days, source, prior = sessions(), read(EVENTS), read(POSITIONS)
    if not days or any(tuple(a["period"]) != PERIOD or list(a["evidence"]) != list(days)
                       for a in (source, prior)):
        return None
    evidence = {}
    for d, day in days.items():
        rows = inspect(day, source["evidence"][d], prior["evidence"][d])
        if rows is None:
            print("Signal or context mismatch", d)
            return None
        evidence[d] = rows
    results = {}
    for name in ("separate", "all"):
        print(name, flush=True)
        results[name] = study(evidence, prior["results"][name]["both"]["forecast"], name == "separate")
        if results[name] is None:
            print("Benchmark mismatch", name)
            return None
    return write(NAME, dict(period=PERIOD, inputs=INPUTS, evidence=evidence, results=results))


if __name__ == "__main__":
    print(run())
