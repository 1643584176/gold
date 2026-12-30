"""One additional trade on a deepened retracement. All amounts in cents."""
import json

import numpy as np

from .m1_execution import cut, net, order, stop_distance, valid
from .m1_idle_swing import sessions
from .m1_market import ROOT, save
from .m1_post_stop import earlier
from .m1_recover31 import replay, report
from .m1_swing_retrace import resolve, setups
from .m1_window_ceiling import disjoint, opportunity, rolling


MODES = ("base", "deep")


def detect(op, close, times, unit, base):
    """First deepening while continuously flat. Later exits cannot change eligibility."""
    edges = [0, *(np.flatnonzero(np.diff(times) != 1)+1).tolist(), len(close)]
    found = []
    for a, z in zip(edges, edges[1:]):
        for event in setups(op[a:z], close[a:z], times[a:z], unit):
            result = resolve(op[a:z], close[a:z], event, "cutoff")
            if result["end"] != "extend":
                continue
            first = a+event["b"]
            deep = first+result["elapsed"]
            if any(t[0] <= deep and (t[4] > first or t[0] > first) for t in base):
                continue
            found.append((deep, first, event["side"], event["price"]))
        if found:
            return min(found)


def placement(day, k, side, target):
    q = day.q
    distance = side*(target-int(q.op[k]))
    if distance <= 0:
        return None
    mirror = int(q.op[k])-side*distance
    stop_width = min(stop_distance(q.close[k-1]), side*(int(q.close[k-1])-mirror))
    if stop_width <= 0:
        return None
    trade = order(day, k, side, distance=stop_width)
    if not valid(trade):
        return None
    # Stops inside a minute precede its close; a pending exit takes the next open.
    hits = np.flatnonzero(side*(q.close[k:trade[4]]-target) >= 0)
    if len(hits):
        return cut(trade, k+int(hits[0])+1), "return"
    return trade, "stop" if trade[4] < day.cutoff else "cutoff"


def insert(day, base, trade):
    """Skip a blocked regular signal and its dependent retries, never queue them."""
    k, end = trade[0], trade[4]
    before = tuple(t for t in base if t[0] < k)
    after = []
    for t in base[len(before):]:
        if t[0] > end:
            after.append(t)
        elif day.times[t[0]] >= 360:
            break
    return (*before, trade, *after)


def planner(units):
    def alternatives(day, base, info, choices):
        plans = dict.fromkeys(choices, base)
        q, n = day.q, day.cutoff
        unit = units.get(day.date)
        if unit is None:
            return None
        signal = detect(q.op[:n], q.close[:n], day.times[:n], unit, base)
        if signal is None:
            return plans
        deep, first, side, target = signal
        k = deep+1
        visible = [(t[0], t[1], None, None, min(t[4], k)) for t in base if t[0] < k]
        if detect(q.op[:k], q.close[:k], day.times[:k], unit, visible) != signal:
            return None
        info.update(first=q.stamps[first], deep=q.stamps[deep], side=side, target=target, unit=unit)
        if k >= n or day.times[k]-day.times[deep] != 1:
            info["skip"] = "cutoff" if k >= n else "gap"
            return plans
        if any(t[0] == k for t in base):
            info["skip"] = "original_first"
            return plans
        result = placement(day, k, side, target)
        if result is None:
            info["skip"] = "invalid_price"
            return plans
        trade, why = result
        sequence = insert(day, base, trade)
        if any(a[4] >= b[0] for a, b in zip(sequence, sequence[1:])):
            return None
        kept = {t[0] for t in sequence}
        info.update(entry=q.stamps[k], exit=q.stamps[trade[4]], why=why, stop=trade[3],
                    price=trade[2], net=net(trade), removed=[q.stamps[t[0]] for t in base if t[0] not in kept])
        plans["deep"] = sequence
        return plans
    return alternatives


def main():
    calendar = json.loads((ROOT/"retrace_scale.json").read_text(encoding="utf-8"))["calendar"]
    variants = planner({r["date"]: r["original"] for r in calendar})
    summaries = {}
    for name, records, start in (("deep_entry", sessions(), "2020-01-01"),
                                 ("deep_entry_early", earlier(), "2017-01-01")):
        if not replay(records, name, start, modes=MODES, variants=variants):
            print("Replay failed", name)
            return
        summaries[name] = report(name, MODES)
        print(name, summaries[name], flush=True)
    windows = rolling(modes=MODES, planner=variants)
    if not windows:
        print("Window replay failed")
        return
    save("deep_entry_windows", windows)
    for mode, rows in windows.items():
        print(mode, opportunity(rows)[:3])
    wins = [r for rows in windows.values() for r in rows if r[2] == "target_reached"]
    print("Combined disjoint", len(disjoint(wins)))
    print(save("deep_entry_summary", summaries))


if __name__ == "__main__":
    main()
