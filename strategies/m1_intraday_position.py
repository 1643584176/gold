"""Compare completed falls and recoveries by location within their own swings."""
from collections import Counter

import numpy as np

from .m1_fixed_clock import read, write
from .m1_intraday_density import zone
from .m1_intraday_profile import run as replay
from .m1_market import prefix
from .m1_recent_quotes import sessions


LABEL = "intraday_position"
NAME = LABEL+"_recent_0_"
CROSSES = ("step_step", "step_leap", "leap_step", "leap_leap")
MODES = ("base", "all_day", "revisit", "roundtrip", "held", "pierced", *CROSSES)


def route(p, lower, upper):
    """Freeze the zone at the signal. Trace the most recent excursion from above the trigger."""
    j = len(p)-1
    signal = int(p[j])
    if signal <= upper:
        return dict(kind="not_above")
    higher = np.flatnonzero(p[:j] > signal)
    if not higher.size:
        return dict(kind="first")
    a = int(higher[-1])
    segment = p[a+1:j]
    visits = np.flatnonzero((segment >= lower) & (segment < upper))
    if not visits.size:
        return dict(kind="skipped" if np.any(segment < lower) else "no_return")
    # Between each pair of boundary contacts, count only strictly interior closes.
    touch = a+1+int(np.flatnonzero(segment <= upper)[0])
    depart = int(np.flatnonzero(p[:touch] >= signal)[-1])
    back = int(np.flatnonzero(p[:j] <= upper)[-1])
    reclaim = back+1+int(np.flatnonzero(p[back+1:] >= signal)[0])
    earlier = np.flatnonzero(p[:a] <= upper)
    start = int(earlier[-1])+1 if earlier.size else 0
    peak = start+int(np.argmax(p[start:a+1]))
    bottom = peak+int(np.argmin(p[peak:j]))
    hi, lo = int(p[peak]), int(p[bottom])
    down, up = touch-depart-1, reclaim-back-1
    return dict(kind=("step" if down else "leap")+"_"+("step" if up else "leap"),
                depth="pierced" if lo < lower else "held", down=down, up=up,
                peak=peak, bottom=bottom, high=hi, low=lo, visit=a+1+int(visits[0]),
                depart=depart, touch=touch, back=back, reclaim=reclaim, open_start=not earlier.size,
                recovery=(signal-lo)/(hi-lo), edge=(upper-lo)/(hi-lo))


def point(day, j):
    z = zone(day, j)
    p = day.q.close[:j+1]
    record = dict(signal=day.q.stamps[j], close=int(p[j]), j=j, area=z["kind"], width=z["width"])
    if z["kind"] in ("sparse", "tie", "gap"):
        return dict(record, kind=z["kind"])
    if day.times[j]-day.times[0] != j:
        return dict(record, kind="gap")
    r = route(p, z["lo"], z["hi"])
    if r["kind"] in CROSSES:
        r["relative_width"] = z["width"]/(r["high"]-r["low"])
    return dict(record, lower=z["lo"], upper=z["hi"], **r)


def context(day, events):
    selected = {m: [] for m in MODES[1:]}
    rows = {}
    for k, tag, side in events:
        if tag != "expand" or side != 1:
            continue
        j = k-1
        r = point(day, j)
        if r != point(prefix(day, k), j):
            return None
        rows[day.q.stamps[k]] = r
        selected["all_day"].append(k)
        if (r["area"] == "fringe" and r["kind"] != "gap"
                and np.any(day.q.close[:j] > day.q.close[j])):
            selected["revisit"].append(k)
        if r["kind"] in CROSSES:
            for m in ("roundtrip", r["depth"], r["kind"]):
                selected[m].append(k)
    return selected, rows


def score(a, b, *, strict=False):
    """Neither nominal quotes nor outcomes enter this distance."""
    if any(a[k] != b[k] for k in ("kind", "depth", "area")):
        return None
    if strict and (a["open_start"] != b["open_start"] or
                   (a["visit"] > a["bottom"]) != (b["visit"] > b["bottom"])):
        return None
    return sum((a[k]-b[k])**2 for k in ("recovery", "edge", "relative_width"))


def matches(rows, *, strict=False):
    """For each new day use earlier years only. Each prior instance is used at most once."""
    available, pairs = {}, []
    for key, r in sorted(rows.items()):
        if r["kind"] not in CROSSES:
            continue
        options = []
        for old, prior in available.items():
            if old[:4] >= key[:4]:
                continue
            d = score(prior, r, strict=strict)
            if d is not None:
                options.append((d, old))
        if options:
            d, old = min(options)
            pairs.append(dict(older=old, newer=key, distance2=d))
            del available[old]
        available[key] = r
    return sorted(pairs, key=lambda pair: (pair["distance2"], pair["newer"]))


def reveal(day, r, *, symmetric=False):
    """Diagnostic only. Stop at the first missing bar, prior peak, prior low or cutoff."""
    high, low = r["high"], r["low"]
    if symmetric:
        high, low = r["close"]+r["width"], r["close"]-r["width"]
    for j in range(r["j"]+1, day.cutoff):
        stamp = day.q.stamps[j]
        if day.times[j] != day.times[j-1]+1:
            return ["gap", stamp, None]
        p = int(day.q.close[j])
        if p >= high:
            return ["high", stamp, p]
        if p <= low:
            return ["low", stamp, p]
    return ["cutoff", day.q.stamps[day.cutoff], None]


def compare(pairs, rows, outcomes):
    """Compare forecasts on exactly the same resolved pairs. No trade uses the labels."""
    counts = Counter()
    for p in pairs:
        a, b = p["older"], p["newer"]
        x, y = outcomes[a][0], outcomes[b][0]
        if not {x, y} <= {"high", "low"}:
            counts["unresolved"] += 1
            continue
        counts["resolved"] += 1
        counts["historical"] += int(x == y)
        counts["continuation"] += int(y == "high")
        if rows[b]["recovery"] == .5:
            counts["equidistant"] += 1
            continue
        near = "high" if rows[b]["recovery"] > .5 else "low"
        counts["near"] += int(near == y)
        counts["only_near"] += int(near == y and x != y)
        counts["only_historical"] += int(near != y and x == y)
    return counts


def price_counts(rows):
    """Audit the discarded exact-price requirement separately, without filtering any setups."""
    total = tied = 0
    prices = Counter()
    on_date = Counter()
    same = Counter()
    for index, (key, row) in enumerate(rows.items()):
        d, p = key[:10], row["close"]
        total += index-on_date[d]
        tied += prices[p]-same[d, p]
        on_date[d] += 1
        prices[p] += 1
        same[d, p] += 1
    return dict(events=len(rows), different_date=total, same_close=tied)


def review():
    old = "intraday_overhead_recent_0_"
    books = read(NAME+"books")
    previous = read(old+"books")
    if (any(v != previous[k] for k, v in books.items() if k.startswith("revisit-")) or
            any(read(NAME+s)["revisit"] != read(old+s)["revisit"] for s in ("trades", "windows"))):
        return None
    data = read(NAME+"events")
    all_events = {k: r for row in data.values() for k, r in row["events"].items()}
    first = {next(iter(v["events"])): next(iter(v["events"].values()))
             for v in data.values() if v["events"]}
    first_complete = {}
    for key, r in all_events.items():
        if r["kind"] in CROSSES:
            first_complete.setdefault(key[:10], key)
    groups = dict(all=all_events, first=first,
                  first_complete={k: all_events[k] for k in first_complete.values()})
    frozen = {group: matches(rows) for group, rows in groups.items()}
    for group, rows in groups.items():
        frozen[group+"_strict"] = matches(rows, strict=True)
    write(NAME+"matches", frozen)
    days = sessions()
    outcomes = {k: reveal(days[k[:10]], r) for k, r in all_events.items() if r["kind"] in CROSSES}
    equal = {k: reveal(days[k[:10]], all_events[k], symmetric=True) for k in outcomes}
    results = {}
    for group, rows in groups.items():
        results[group] = dict(n=len(rows), kinds=Counter(r["kind"] for r in rows.values()),
                              depth=Counter(r["depth"] for r in rows.values() if "depth" in r))
    paired = {g: dict(swing=compare(pairs, all_events, outcomes),
                      symmetric=compare(pairs, all_events, equal)) for g, pairs in frozen.items()}
    coverage = dict(all=price_counts(all_events),
                    roundtrip=price_counts({k: all_events[k] for k in outcomes}))
    return write(NAME+"review", dict(groups=results, outcomes=outcomes, equal=equal,
                                     paired=paired, coverage=coverage))


def run():
    if replay(LABEL, MODES, context):
        return review()
    return None


if __name__ == "__main__":
    print(run())
