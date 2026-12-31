"""Freeze the first return into a dense closing range before any later expansion."""
from collections import Counter
from datetime import datetime, timedelta
from statistics import median

import numpy as np

from .m1_fixed_clock import read, write
from .m1_intraday_density import densest, zone
from .m1_intraday_position import NAME as REFERENCE, context as position
from .m1_intraday_profile import run as replay
from .m1_market import prefix
from .m1_two_directions import step


LABEL = "intraday_descent"
NAME = LABEL+"_recent_0_"
CONTROLS = ("base", "all_day", "revisit", "step_step")
TIMING = ("arrival", "edge", "middle", "median")
CONDITIONS = ("before_high", "swept", "held")
MODES = (*CONTROLS, *TIMING, *CONDITIONS)


def descent(day, j, lower, upper):
    """Last peak of this excursion. Use only closes strictly between peak and upper edge."""
    p, times = day.q.close, day.times
    if p[j-1] < upper or not lower <= p[j] < upper:
        return None
    start = j-1
    while start and p[start-1] >= upper:
        start -= 1
    if times[j]-times[start] != j-start:
        return None
    peak = j-1-int(np.argmax(p[start:j][::-1]))
    high = int(p[peak])
    interior = sorted(int(x) for x in p[peak+1:j] if upper < x < high)
    n = len(interior)
    if not n:
        return None
    return dict(j=j, lower=lower, upper=upper, start=start, peak=peak, high=high, n=n,
                median2=interior[(n-1)//2]+interior[n//2], close=int(p[j]))


def freeze(day):
    """Only a falling close can enter the range from above. No earlier zone is reused."""
    p = day.q.close
    end = min(day.cutoff, len(p))
    rows, counts = [], Counter()
    for i in np.flatnonzero(p[1:end] < p[:end-1]):
        j = int(i)+1
        w = step(day, j)
        count, spans = densest(p[:j], w)
        lo, upper = spans[0][0], spans[-1][1]+w
        if count < 2:
            counts["sparse"] += 1
            continue
        if spans[-1][1] >= lo+w:
            counts["tie"] += 1
            continue
        if p[j-1] < upper or p[j] >= upper:
            continue
        if p[j] < lo:
            counts["jump"] += 1
            continue
        view = prefix(day, j+1)
        z = zone(view, j)
        if z["lo"] != lo or z["hi"] != upper:
            return None
        if z["kind"] == "gap":
            counts["gap"] += 1
            continue
        row = descent(view, j, lo, upper)
        if row is None:
            counts["no_middle"] += 1
            continue
        rows.append(row)
    return rows, counts


def observe(day, row):
    """Arm independent references at the same close. The first recovery consumes each one."""
    q, clock = day.q, day.times
    j = row["j"]
    levels = dict(edge=2*row["upper"], middle=row["upper"]+row["high"], median=row["median2"])
    levels = {k: int(v) for k, v in levels.items()}
    hit = {}
    first_high = sweep = None
    end = min(day.cutoff, len(q.close))
    for i in range(j, end):
        if i > j and clock[i]-clock[i-1] != 1:
            return dict(hit, end="gap")
        if i+1 >= day.cutoff:
            return dict(hit, end="cutoff")
        if clock[i+1]-clock[i] != 1:
            return dict(hit, end="gap")
        if i == j:
            hit["arrival"] = i+1
            continue
        if first_high is None and q.high[i] >= row["high"]:
            first_high = i
        if sweep is None and q.close[i] < row["lower"]:
            sweep = i
        for name, level in levels.items():
            if name in hit or 2*int(q.close[i]) < level:
                continue
            hit[name] = i+1
            if name == "median":
                hit["peak_state"] = ("untouched" if first_high is None else
                                     "simultaneous" if first_high == i else "prior")
                hit["depth"] = "swept" if sweep is not None else "held"
        if all(k in hit for k in levels):
            return dict(hit, end="complete")
    return dict(hit, end="pending" if len(q.close) < day.cutoff else "cutoff")


def entries(day, row):
    hit = observe(day, row)
    result = {}
    for name in TIMING:
        if name not in hit:
            continue
        k = hit[name]
        view = prefix(day, k)
        check = observe(view, row)
        if check.get(name) != k:
            return None
        result[name] = k
        if name == "median":
            if (check.get("depth"), check.get("peak_state")) != (hit["depth"], hit["peak_state"]):
                return None
            if hit["peak_state"] == "untouched":
                result["before_high"] = k
            result[hit["depth"]] = k
    return result, hit


def context(day, events):
    original = position(day, events)
    frozen = freeze(day)
    if original is None or frozen is None:
        return None
    rows, counts = frozen
    selected = {m: set(original[0].get(m, [])) for m in MODES[1:]}
    history = {}
    for row in rows:
        result = entries(day, row)
        if result is None:
            return None
        orders, hit = result
        for m, k in orders.items():
            selected[m].add(k)
        history[day.q.stamps[row["j"]]] = dict(row, hit=hit,
                                               entries={m: day.q.stamps[k] for m, k in orders.items()})
    return {m: sorted(v) for m, v in selected.items()}, dict(frozen=history, excluded=counts)


def reference_state(day, rows):
    """Classify an observed recovery by the references still open at that close."""
    starts = {r["j"]: r for r in rows}
    recoveries = {r["hit"]["median"]-1 for r in starts.values() if "median" in r["hit"]}
    states = {}
    pending = []
    newest = None
    for j in sorted(starts.keys() | recoveries):
        pending = [p for p in pending if day.times[j]-day.times[p["j"]] == j-p["j"]]
        if j in recoveries:
            price = 2*int(day.q.close[j])
            tops = [p["median2"] for p in pending if p["high"] > newest["high"]]
            if not pending or pending[-1] is not newest or price < newest["median2"]:
                states[j+1] = "older"
            elif not tops:
                states[j+1] = "single"
            else:
                states[j+1] = "below_older" if price < max(tops) else "both"
            pending = [p for p in pending if price < p["median2"]]
        if j in starts:
            newest = starts[j]
            pending.append(newest)
    return states


def attribution(data, logs):
    from .m1_recent_quotes import sessions

    days = sessions()
    original = {t["entry"]: t for t in logs["base"] if t["ounces"] == 20}
    changed = {t["entry"]: t for t in logs["median"] if t["ounces"] == 20}
    eligible, filled = Counter(), Counter()
    delayed = []
    extra = []
    for date, report in data.items():
        day = days[date]
        states = reference_state(day, report["events"]["frozen"].values())
        plan = report["plans"]["median"]
        if sorted(day.q.stamps[k] for k in states) != plan["eligible"]:
            return None
        for k, label in states.items():
            eligible[label] += 1
            stamp = day.q.stamps[k]
            if stamp in plan["added"] and stamp in changed:
                filled[label] += 1
                extra.append(changed[stamp]["pnl"])
        for stamp in plan["postponed"]:
            after = (datetime.fromisoformat(stamp)+timedelta(minutes=1)).isoformat()
            u, v = original.get(stamp), changed.get(after)
            if u and v and all(u[k] == v[k] for k in ("side", "stop", "exit")):
                delayed.append(v["pnl"]-u["pnl"])
    delta = sum(t["pnl"] for t in logs["median"])-sum(t["pnl"] for t in logs["base"])
    return dict(eligible=eligible, filled=filled, added=len(extra), extra_net=sum(extra),
                matched=len(delayed), delayed_change=sum(delayed), delta=delta,
                remaining=delta-sum(extra)-sum(delayed))


def review():
    data, books, logs, wins = (read(NAME+s) for s in ("events", "books", "trades", "windows"))
    ref = read(REFERENCE+"books")
    for m in ("revisit", "step_step"):
        if (logs[m] != read(REFERENCE+"trades")[m] or wins[m] != read(REFERENCE+"windows")[m]
                or any(v != ref[k] for k, v in books.items() if k.startswith(m+"-"))):
            return None
    daily = books["median-0-0"][-1]
    info = {"all": Counter(), "first": Counter()}
    actual = {t["entry"] for t in logs["median"] if t["ounces"] == 20}
    outcomes = {}
    excluded = Counter()
    for d, value in data.items():
        frozen = value["events"]["frozen"]
        excluded.update(value["events"]["excluded"])
        plan = value["plans"]["median"]
        waves = value["plans"]["all_day"]["eligible"]
        fills = actual.intersection(plan["added"])
        outcomes[d] = dict(expansions=len(waves), setups=len(frozen), entries=sorted(fills),
                           change=daily[d]-books["base-0-0"][-1][d])
        # All references to old expansions are diagnostic, after scheduling and replay.
        used = set()
        for i, (signal, r) in enumerate(frozen.items()):
            stamp = r["entries"].get("median")
            keys = ["setups"]
            if stamp is None:
                keys.append("no_median_"+r["hit"]["end"])
            else:
                keys.extend(("recovered", r["hit"]["depth"], r["hit"]["peak_state"]))
                if stamp not in used:
                    used.add(stamp)
                    next_wave = next((k for k in waves if k > signal), None)
                    timing = ("none_later" if next_wave is None else "earlier" if stamp < next_wave
                              else "same" if stamp == next_wave else "later")
                    keys.extend(("unique", timing))
                    if stamp in fills:
                        keys.extend(("filled", "filled_"+timing))
                        if not waves:
                            keys.append("filled_no_wave_day")
                else:
                    keys.append("merged")
            info["all"].update(keys)
            if not i:
                info["first"].update(keys)
        if used != set(plan["eligible"]):
            return None
    counts = Counter()
    for m in MODES:
        amounts = [r[3] for r in books[m+"-0-0"][0] if r[2] != "pending"]
        counts[m] = median(amounts)
    effects = attribution(data, logs)
    if not effects or effects["added"] != info["all"]["filled"]:
        return None
    return write(NAME+"review", dict(stats=info, excluded=excluded, days=outcomes,
                                     account_median=counts, effects=effects))


def run():
    if replay(LABEL, MODES, context):
        return review()
    return None


if __name__ == "__main__":
    print(run())
