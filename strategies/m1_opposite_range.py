"""Compare first passages at pre-existing, unfilled opposite price ranges. No orders."""
from collections import Counter, defaultdict

import numpy as np

from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_range_separation import NAME as SOURCE, events, passage
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions

NAME = "opposite_range_recent"
STATES = ("ahead", "inside", "clear")
PAIRS = (("ahead", "clear"), ("inside", "clear"), ("inside", "ahead"))


def ranges(day, signals):
    """Maintain both directions at every close, including bars with no new event."""
    q = day.q
    live = {1: [], -1: []}
    by_close = {e[2]-1: e for e in signals}
    for j in range(day.cutoff-1):
        if j and day.times[j] != day.times[j-1]+1:
            live = {1: [], -1: []}
        price = int(q.close[j])
        # A down range is filled by a close at its upper edge, an up range at its lower.
        if live[-1]:
            live[-1] = [r for r in live[-1] if price < r[2]]
        if live[1]:
            live[1] = [r for r in live[1] if price > r[1]]
        if j not in by_close:
            continue
        i, _, k, side, dist = by_close[j]
        zone = live[-side][-1] if live[-side] else None
        state = "clear"
        if zone:
            _, lower, upper = zone
            near = lower if side > 0 else upper
            offset = side*(near-price)
            if offset <= 0:
                state = "inside"
            elif offset <= dist:
                state = "ahead"
        yield state, zone
        if side > 0:
            live[side].append((k, int(q.high[i]), int(q.low[j])))
        else:
            live[side].append((k, int(q.high[j]), int(q.low[i])))


def truncated(day, prior, signal):
    """Reconstruct the newest surviving interval backwards on a price-truncated prefix."""
    first, _, k, side, distance = signal
    if len(day.q.close) != k or list(events(day, start=first)) != [signal]:
        return None
    q = day.q
    value = int(q.close[-1])
    for i, _, opening, direction, _ in reversed(prior):
        if direction == side:
            continue
        j = opening-1
        if day.times[k-1]-day.times[j] != k-1-j:
            break
        if side > 0:
            lower, upper = int(q.high[j]), int(q.low[i])
            if int(q.close[j:k].max()) >= upper:
                continue
            state = "inside" if value >= lower else "ahead" if value+distance >= lower else "clear"
        else:
            lower, upper = int(q.high[i]), int(q.low[j])
            if int(q.close[j:k].min()) <= lower:
                continue
            state = "inside" if value <= upper else "ahead" if value-distance <= upper else "clear"
        return state, (opening, lower, upper)
    return "clear", None


def inspect(day, saved):
    signals = list(events(day))
    if [list(e) for e in signals] != [v[:5] for v in saved]:
        return None
    output, past = [], []
    last = -1
    for signal, label, old in zip(signals, ranges(day, signals), saved, strict=True):
        _, _, k, side, dist = signal
        if label != truncated(prefix(day, k), past, signal):
            return None
        past.append(signal)
        end, outcome = passage(day, k, dist)
        separate = k > last
        if old[5:] != [end, outcome, separate]:
            return None
        if separate:
            last = end
        state, zone = label
        output.append(dict(k=k, side=side, distance=dist, state=state, zone=zone,
                           result=side*outcome, separate=separate, end=end))
    return output


def nearest(left, right):
    """Maximum number of unique pairs, minimum total absolute distance. Ignore outcomes."""
    if len(left) > len(right):
        return [(b, a) for a, b in nearest(right, left)]
    if not left:
        return []
    order = lambda r: (r["distance"], r["k"])
    a, b = sorted(left, key=order), sorted(right, key=order)
    n, m = len(a), len(b)
    cost = [[0]*(m+1)]+[[10**12]*(m+1) for _ in a]
    for i in range(1, n+1):
        for j in range(i, m+1):
            diff = abs(a[i-1]["distance"]-b[j-1]["distance"])
            cost[i][j] = min(cost[i][j-1], cost[i-1][j-1]+diff)
    pairs = []
    while n:
        if cost[n][m] != cost[n][m-1]:
            pairs.append((a[n-1], b[m-1]))
            n -= 1
        m -= 1
    return pairs[::-1]


def matched(rows, left, right, width):
    bins = defaultdict(lambda: defaultdict(list))
    for r in rows:
        bins[r["side"], r["distance"]//width][r["state"]].append(r)
    return [pair for group in bins.values() for pair in nearest(group[left], group[right])]


def frequencies(rows):
    groups = {}
    for state in (*STATES, "far", "absent"):
        chosen = [r for r in rows if r["state"] == state or (r["state"] == "clear"
                  and state == ("far" if r["zone"] else "absent"))]
        groups[state] = dict(count=len(chosen), same=sum(r["result"] == 1 for r in chosen),
                             reverse=sum(r["result"] == -1 for r in chosen),
                             unresolved=sum(r["result"] == 0 for r in chosen))
    return groups


def contrast(dates, left, right, width, *, far_only=False):
    counts, months, ids = Counter(), defaultdict(Counter), {}
    for d, group in dates.items():
        if far_only:
            group = [r for r in group if r["state"] != "clear" or r["zone"]]
        pairs = matched(group, left, right, width)
        if not pairs:
            continue
        ids[d] = [(a["k"], b["k"]) for a, b in pairs]
        day = Counter()
        for a, b in pairs:
            x, y = a["result"], b["result"]
            day["pairs"] += 1
            day["distance_gap"] += abs(a["distance"]-b["distance"])
            if not x or not y:
                day["unknown"] += 1
                continue
            day["resolved"] += 1
            day["left"] += int(x > 0)
            day["right"] += int(y > 0)
            day["left_only"] += int(x > y)
            day["right_only"] += int(y > x)
        counts.update(day)
        months[d[:7]].update(day)
    # Keep month dependence intact. Diagnostic spread, not a forecast for a new period.
    blocks = np.array([[c["left"]-c["right"], c["resolved"]] for c in months.values()
                       if c["resolved"]], dtype=np.int64)
    report = dict(counts=counts, days=len(ids), months=months)
    if counts["resolved"]:
        sample = np.random.default_rng(20261231).integers(len(blocks), size=(4000, len(blocks)))
        totals = blocks[sample].sum(axis=1)
        report["month_range_pp"] = np.quantile(100*totals[:, 0]/totals[:, 1], [.025, .975]).tolist()
        report["delta_pp"] = 100*(counts["left"]-counts["right"])/counts["resolved"]
    if width == 100 and not far_only:
        report["pairs"] = ids
    return report


def split_state(r):
    if r["state"] != "clear":
        return r["state"]
    return "far" if r["zone"] else "absent"


def triples(rows, focus, width=100):
    """Match to both controls in the same stratum, using its smallest group as anchor."""
    labels = (focus, "far", "absent")
    bins = defaultdict(lambda: defaultdict(list))
    for r in rows:
        bins[r["side"], r["distance"]//width][split_state(r)].append(r)
    for group in bins.values():
        anchor = min((group[k] for k in labels), key=len)
        if anchor:
            aligned = [[b for _, b in nearest(anchor, group[k])] for k in labels]
            yield from zip(*aligned, strict=True)


def common_support(dates, focus):
    totals, ids = Counter(), {}
    for d, rows in dates.items():
        for trio in triples(rows, focus):
            ids.setdefault(d, []).append([r["k"] for r in trio])
            totals["matched"] += 1
            if any(r["result"] == 0 for r in trio):
                continue
            totals["resolved"] += 1
            for r in trio:
                totals[split_state(r)] += int(r["result"] > 0)
    return dict(counts=totals, ids=ids)


def forecast(dates):
    """Freeze 2025 counts. Score 2026 without selecting on later same-day matches."""
    train = defaultdict(Counter)
    for d, rows in dates.items():
        if not d.startswith("2025"):
            continue
        for r in rows:
            if not r["result"]:
                continue
            key = (r["side"], r["distance"]//100)
            for k in (key[:1], key, (*key, "group", r["state"]), (*key, "split", split_state(r))):
                train[k]["count"] += 1
                train[k]["same"] += int(r["result"] > 0)

    def estimate(key, parent):
        cell = train[key]
        return (cell["same"]+20*parent)/(cell["count"]+20)

    months = defaultdict(Counter)
    for d, rows in dates.items():
        if not d.startswith("2026"):
            continue
        out = months[d[:7]]
        for r in rows:
            key = (r["side"], r["distance"]//100)
            side = train[key[:1]]
            if not side["count"]:
                return None
            base = estimate(key, side["same"]/side["count"])
            estimates = dict(base=base, group=estimate((*key, "group", r["state"]), base),
                             split=estimate((*key, "split", split_state(r)), base))
            if r["result"] == 0:
                out["unresolved"] += 1
                continue
            y = int(r["result"] > 0)
            out["resolved"] += 1
            for name, value in estimates.items():
                out[name+"_error"] += (value-y)**2
                out[name+"_correct"] += int((value-.5)*(y-.5) > 0)
                out[name+"_ties"] += int(value == .5)
                if (value-.5)*(base-.5) < 0:
                    changed = "fixed" if (value-.5)*(y-.5) > 0 else "spoiled"
                    out[name+"_"+changed] += 1
    total = Counter()
    for row in months.values():
        total.update(row)
    if not total["resolved"]:
        return None
    scores = {mode: total[mode+"_error"]/total["resolved"] for mode in ("base", "group", "split")}
    return dict(total=total, months=months, brier=scores)


def summary(dates):
    rows = [r for group in dates.values() for r in group]
    contrasts = {}
    for left, right in PAIRS:
        key = left+"_"+right
        contrasts[key] = {str(w): contrast(dates, left, right, w) for w in (100, 50, 1)}
        if right == "clear":
            contrasts[key]["far_only"] = contrast(dates, left, right, 100, far_only=True)
    common = {focus: common_support(dates, focus) for focus in ("ahead", "inside")}
    return dict(groups=frequencies(rows), comparisons=contrasts, triples=common)


def run():
    days, ref = sessions(), read(SOURCE)
    if not days or tuple(ref["period"]) != PERIOD or list(ref["evidence"]) != list(days):
        return None
    evidence = {}
    for d, day in days.items():
        output = inspect(day, ref["evidence"][d])
        if output is None:
            print("Check range or passage", d)
            return None
        evidence[d] = output
    results = {}
    for label in ("all", "separate"):
        results[label] = {}
        for year in (*ref["counts"], "both"):
            dates = {d: [r for r in rows if label == "all" or r["separate"]]
                     for d, rows in evidence.items() if year == "both" or d.startswith(year)}
            report = summary(dates)
            if year == "both":
                report["forecast"] = forecast(dates)
                if not report["forecast"]:
                    return None
            results[label][year] = report
            groups = [report["groups"][s] for s in STATES]
            if year != "both":
                old = ref["counts"][year][label]
                if (sum(g["count"] for g in groups) != old["events"]
                        or sum(g["same"] for g in groups) != old["same"]
                        or sum(g["reverse"] for g in groups) != old["resolved"]-old["same"]):
                    return None
            print(label, year, groups, flush=True)
            for key, tests in report["comparisons"].items():
                print(key, [(w, t["counts"]["resolved"], round(t.get("delta_pp", 0), 2))
                            for w, t in tests.items()], flush=True)
    return write(NAME, dict(period=PERIOD, evidence=evidence, results=results))


if __name__ == "__main__":
    print(run())
