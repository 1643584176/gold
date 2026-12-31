"""Hindsight diagnostics on frozen timeout dates. Never used by the signal generator."""
from collections import Counter, defaultdict

import numpy as np

from .m1_accounts import INITIAL, TARGET, local
from .m1_fixed_clock import read, write
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


GOAL = TARGET-INITIAL
FLEXIBLE = ("skip", "entry", "exit", "either", "both")
HELD = ("failed", "conflict", "regular", "all", "earlier", "uncovered")


def endpoints(day, trade, event):
    """Compare endpoint freedoms. Execution at the exit minute's open precedes any stop."""
    q = day.q
    k, end = (q.stamps.index(trade[key]) for key in ("entry", "exit"))
    old = trade["pnl"]
    result = dict.fromkeys(FLEXIBLE, 0)
    result.update(dict.fromkeys(HELD, old))
    if k >= end:
        return result
    side = trade["side"]
    buy = q.op[k:end+1]+q.spread[k-1:end]+20
    sell = q.op[k:end+1]-20
    enter, leave = (buy, sell) if side == 1 else (-sell, -buy)
    prices = (leave[1:]-enter[0])*20
    result["skip"] = max(0, int(prices[-1]))
    result["entry"] = max(0, 20*int(leave[-1]-enter[:-1].min()))
    result["exit"] = max(0, int(prices.max()))
    result["either"] = max(result["entry"], result["exit"])
    result["both"] = max(0, 20*int((leave[1:]-np.minimum.accumulate(enter[:-1])).max()))
    # These four comparisons must retain all original orders and losses unless
    # there is a strictly better exit after the relevant completed bar.
    result["all"] = max(old, int(prices.max()))
    if day.times[k] >= 360:
        result["regular"] = result["all"]
    if event:
        for mode, field in (("conflict", "signal"), ("failed", "first_at")):
            if mode == "failed" and event["first"] != "breach":
                continue
            j = max(k, q.stamps.index(event[field]))
            if j < end:
                result[mode] = max(old, int(prices[j-k:].max()))
    # Attribute the missing opportunity to a late signal or no qualifying signal.
    # Both tests use future cohort membership, so neither is a trading rule.
    result["earlier"] = result["regular"] if event else old
    result["uncovered"] = result["conflict"] if event else result["regular"]
    return result


def peak(rows, key):
    """Retain chronological fills and stop at any booked profit after four opening days."""
    seen = set()
    running = best = 0
    for row in rows:
        running += row[key]
        seen.add(row["day"])
        if len(seen) >= 4:
            best = max(best, running)
    return best


def run():
    ref = read("recent_sequence")
    signals = read("pivot_race_recent_0_events")
    if any(tuple(v["period"]) != PERIOD for v in (ref, signals)):
        return None
    original = read("base_recent_trades")
    events = {r["entry"]: r for r in signals["observed"] if r["selected"]}
    days = sessions()
    data = defaultdict(list)
    for trade in original:
        stamp = trade["entry"]
        d = stamp[:10]
        if d not in ref["days"]:
            continue
        if trade["ounces"] != 20:
            return None
        r = endpoints(days[d], trade, events.get(stamp))
        if (not r["failed"] <= r["conflict"] <= r["regular"] <= r["all"]
                or not r["conflict"] <= min(r["earlier"], r["uncovered"])
                or max(r["earlier"], r["uncovered"]) > r["regular"]
                or not r["skip"] <= min(r["entry"], r["exit"]) <= r["either"] <= r["both"]):
            return None
        data[d].append(dict(entry_at=stamp, day=local(stamp), old=trade["pnl"], **r))
    accounts = []
    for a in ref["accounts"]:
        rows = [r for d in a["dates"] for r in data[d]]
        if sum(r["old"] for r in rows) != a["actual"]:
            return None
        outcome = {key: peak(rows, key) for key in HELD}
        for key in FLEXIBLE:
            total = sum(r[key] for r in rows)
            if total >= GOAL and len({r["day"] for r in rows if r[key] > 0}) < 4:
                return None
            outcome[key] = total
        if outcome["both"] != a["inside"]["same"]:
            return None
        # Minimum number of trades that require moving both endpoints if the
        # better single endpoint is already free on every trade.
        deficit = GOAL-outcome["either"]
        gains = sorted((r["both"]-r["either"] for r in rows), reverse=True)
        need = 0
        while deficit > 0 and need < len(gains):
            deficit -= gains[need]
            need += 1
        accounts.append(dict(start=a["start"], actual=a["actual"], **outcome,
                             need_both=need if deficit <= 0 else None))
    for key in HELD+FLEXIBLE:
        print(key, sum(a[key] >= GOAL for a in accounts), max(a[key] for a in accounts))
    missed = [a for a in accounts if a["conflict"] < GOAL <= a["regular"]]
    print("Missed", len(missed), {k: sum(a[k] >= GOAL for a in missed)
                                  for k in ("earlier", "uncovered")})
    print("Both", Counter(a["need_both"] for a in accounts))
    return write("pivot_capacity_recent", dict(period=PERIOD, accounts=accounts, days=data))


if __name__ == "__main__":
    print(run())
