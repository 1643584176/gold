"""First early spread expansion and recovery, following or fading the mid move."""
import json
from collections import Counter, defaultdict
from statistics import median

import numpy as np

from .m1_execution import cut, net, order, valid
from .m1_idle_swing import sessions
from .m1_market import FILES, ROOT, prefix, save
from .m1_post_stop import earlier
from .m1_recover31 import replay, report
from .m1_window_ceiling import disjoint, opportunity, rolling


MODES = ("base", "follow", "fade")


def detect(day):
    """Spread and mid changes use half-cent units to keep ties exact."""
    t, q = day.times, day.q
    end = min(len(q.close), day.cutoff, int(t.searchsorted(315)))
    # The project floor is 20 cents, so no smaller spike can qualify.
    for j in np.flatnonzero(q.spread[:end] >= 40):
        j = int(j)
        if j < 30 or not np.all(np.diff(t[j-30:j+1]) == 1):
            continue
        twice = int(2*median(map(int, q.spread[j-30:j])))
        if q.spread[j] < twice:
            continue
        for p in range(j+1, end):
            if t[p] != t[p-1]+1:
                return j, twice, None, None, "gap"
            if 2*q.spread[p] <= twice:
                delta = 2*int(q.close[p]-q.close[j-1])+int(q.spread[p]-q.spread[j-1])
                return j, twice, p, delta, None
        return j, twice, None, None, "unrecovered"
    return None


def alternatives(day, base, info, choices):
    plans = dict.fromkeys(choices, base)
    event = detect(day)
    if event is None:
        return plans
    j, twice, p, delta, skip = event
    q = day.q
    info.update(spike=q.stamps[j], median2=twice, spread=q.spread[j])
    if skip:
        info["skip"] = skip
        return plans
    k = p+1
    if detect(prefix(day, k)) != event:
        return None
    info.update(recovery=q.stamps[p], delta2=delta)
    end = min(day.cutoff, int(day.times.searchsorted(345)))
    if not delta or k >= end or base[0][0] <= k:
        info["skip"] = "flat" if not delta else "cutoff" if k >= end else "original_first"
        return plans
    off = int(day.times[base[0][0]] < 360)
    side = 1 if delta > 0 else -1
    info.update(entry=q.stamps[k], gap=int(day.times[k]-day.times[p])-1,
                replaced=q.stamps[base[0][0]] if off else None)
    for mode, direction in (("follow", side), ("fade", -side)):
        trade = order(day, k, direction)
        if not valid(trade):
            info[mode] = {"skip": "invalid_stop"}
            continue
        if trade[4] >= end:
            trade = cut(trade, end)
        if off < len(base) and trade[4] >= base[off][0]:
            return None
        plans[mode] = (trade, *base[off:])
        info[mode] = dict(side=direction, exit=q.stamps[trade[4]], net=net(trade))
    return plans


def coverage():
    """Count raw MT5 spread values before the trading floor, on replay dates only."""
    dates, events = set(), {}
    for name in ("spread_recovery_early", "spread_recovery"):
        data = json.loads((ROOT/(name+".json")).read_text(encoding="utf-8"))
        books = json.loads((ROOT/data["accounts"]).read_text(encoding="utf-8"))
        dates.update(books["base-0-0"][-1])
        events.update(data["events"])
    years = defaultdict(Counter)
    seen = set()
    # Both samples begin after the 2016 file boundary.
    with FILES[1].open(encoding="utf-8") as source:
        for line in source:
            date = line[:10]
            if date not in dates or line[11:16] >= "05:15":
                continue
            seen.add(date)
            raw = int(line.split(",")[6])
            counts = years[date[:4]]
            counts["minutes"] += 1
            counts["zero"] += raw == 0
            counts["at_or_below_floor"] += raw <= 20
            counts["at_least_40"] += raw >= 40
    for date in sorted(dates):
        counts = years[date[:4]]
        event = events.get(date, {})
        counts["days"] += 1
        counts["with_quotes"] += date in seen
        counts["spikes"] += bool(event)
        counts["recoveries"] += "recovery" in event
        counts["eligible"] += "entry" in event
    return years


def main():
    summaries = {}
    for name, start, records in (
            ("spread_recovery_early", "2017-01-01", earlier()),
            ("spread_recovery", "2020-01-01", sessions()),
            ("spread_recovery_ex2020", "2021-01-01",
             ((day, row) for day, row in sessions() if day.date >= "2021-01-01"))):
        if not replay(records, name, start, modes=MODES, variants=alternatives):
            print("Replay failed", name)
            return
        summaries[name] = report(name, MODES)
    print(save("spread_recovery_summary", summaries), flush=True)
    print(save("spread_recovery_coverage", coverage()), flush=True)
    windows = rolling(modes=MODES, planner=alternatives)
    if not windows:
        print("Window replay failed")
        return
    print(save("spread_recovery_windows", windows))
    for mode, rows in windows.items():
        print(mode, opportunity(rows)[:3])
    wins = [a for rows in windows.values() for a in rows if a[2] == "target_reached"]
    print("Combined disjoint", len(disjoint(wins)))


if __name__ == "__main__":
    main()
