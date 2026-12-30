"""Hindsight coverage of uninterrupted four-unit legs by the frozen daily plans."""
import json
from collections import Counter
from itertools import groupby

from .m1_idle_swing import SOURCE
from .m1_market import ROOT, get_day, quote_index, save


def daily_orders(plan):
    """Use the adjusted plan whenever supplied, matching m1_idle_swing.prepare."""
    return plan["both"] if "both" in plan else plan["base"]


def coverage(day, trades, signals):
    """Use inclusive occupation, including the open following a target close."""
    stamps, times = day.q.stamps, day.times
    indexes = {stamp: i for i, stamp in enumerate(stamps)}
    orders = [(indexes[t[0]], indexes[t[1]], t[2]) for t in trades]
    rows = []
    for r in signals:
        k = indexes[r["bar"]]+1
        held = next((d for start, end, d in orders if start <= k <= end), None)
        if k >= day.cutoff or times[k]-times[k-1] != 1:
            stage = "no_open"
        elif held:
            stage = "occupied"
        else:
            stage = "after" if any(end < k for _, end, _ in orders) else "before"
        row = dict(bar=r["bar"], side=r["side"], stage=stage, end=r["end"])
        rows.append(row)
        if r["end"] != "target":
            continue
        z = indexes[r["hit"]]+1
        if not k < z <= day.cutoff:
            return None
        if times[k]-times[k-1] != 1 or times[z]-times[z-1] != 1:
            group = "gap"
        elif held:
            group = "same" if held == r["side"] else "opposite"
        elif any(k < start <= z for start, _, _ in orders):
            group = "later"
        else:
            group = "free"
        row.update(entry=stamps[k], hit=r["hit"], exit=stamps[z], group=group)
    return rows


def summarize(rows):
    targets = [r for r in rows if r["end"] == "target"]
    free = [r for r in targets if r["group"] == "free"]
    return dict(starts=Counter(r["stage"] for r in rows),
                groups=Counter(r["group"] for r in targets),
                days=len({r["bar"][:10] for r in targets}),
                free_by_stage=Counter(r["stage"] for r in free),
                free_days=len({r["bar"][:10] for r in free}),
                free_by_year=Counter(r["bar"][:4] for r in free),
                free_by_side=Counter(r["side"] for r in free))


def main():
    signals = json.loads((ROOT/"swing_sides.json").read_text(encoding="utf-8"))["rows"]
    plans = json.loads(SOURCE.read_text(encoding="utf-8"))
    index, rows = quote_index(), []
    current = (r for r in signals if r["bar"] >= "2020")
    for date, group in groupby(current, key=lambda r: r["bar"][:10]):
        batch = coverage(get_day(date, index), daily_orders(plans[date]), group)
        if batch is None:
            print("Invalid target times", date)
            return
        rows.extend(batch)
    summary = summarize(rows)
    print(summary)
    print(save("swing_coverage", dict(summary=summary, source=SOURCE.name, rows=rows)))


if __name__ == "__main__":
    main()
