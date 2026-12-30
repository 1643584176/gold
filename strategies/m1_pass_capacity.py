"""Optimistic price and calendar bounds, never a tradable strategy or a ledger."""
from datetime import date, timedelta

import numpy as np

from .m1_clock_replay import PERIODS
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day


LIMITS = (1, 2, 3, 4, *range(8, 17), 32)
TARGET = 1_000_000


def unlimited(buy, sell, allowed=None):
    """At an open, allow both sides (2), a single side (+/-1), or exits only (0)."""
    cash = 0
    long = short = -10**12
    sides = [2]*len(buy) if allowed is None else allowed
    for ask, price, side in zip(buy.tolist(), sell.tolist(), sides, strict=True):
        cash = max(cash, long+price, short-ask)
        if side in (1, 2):
            long = max(long, cash-ask)
        if side in (-1, 2):
            short = max(short, cash+price)
    return cash


def capacity(bid, spread, extra=0, limits=LIMITS):
    """Perfect hindsight at M1 opens, one 20 oz position; reversals at one open allowed."""
    buy = bid+spread+20+extra//2
    sell = bid-20-extra//2
    cash = unlimited(buy, sell)
    out = {"unlimited": 20*cash}
    # For each exit, use the best attainable earlier balance minus the entry cost.
    best = np.zeros_like(bid)
    for n in range(1, max(limits, default=0)+1):
        if best[-1] < cash:
            up = sell+np.maximum.accumulate(best-buy)
            down = np.maximum.accumulate(best+sell)-buy
            best = np.maximum.accumulate(np.maximum(best, np.maximum(up, down)))
        if n in limits:
            out[str(n)] = 20*int(best[-1])
    return out


def calendar(days, begin, limit, target=TARGET, minimum=4):
    """Relax all constraints except available profits, opening days and the 14-day clock.

    A win consumes its date; the next account starts that date but cannot trade
    until a later session. A timeout leaves the reset day free. A pending tail
    earns no win. Give the oracle the choice to let an eligible account expire.
    """
    start = date.fromisoformat(begin)
    length = (date.fromisoformat(max(days))-start).days+1
    profits = [days.get((start+timedelta(days=i)).isoformat(), {}).get(limit)
               for i in range(length)]
    edges = {}
    for i in range(length):
        for used in (0, 1):
            spent, quotes = 0, 0
            choices = []
            for j in range(i+used, min(length, i+14)):
                if profits[j] is not None:
                    spent += profits[j]
                    quotes += 1
                    if quotes >= minimum and spent >= target:
                        choices.append(j)
            edges[i, used] = choices

    # Maximize wins/ended exactly by repeatedly maximizing wins - rate*ended.
    # All 14 offsets share the Bellman table for each trial rational rate.
    def optimize(num, den):
        table = {}
        for i in range(length-1, -1, -1):
            for used in (1, 0):
                w, f = table.get((i+14, 0), (0, 0))
                f += int(i+14 < length)
                for j in edges[i, used]:
                    a, b = table[j, 1]
                    if ((a+1)*(den-num)-b*num, a+1) > (w*(den-num)-f*num, w):
                        w, f = a+1, b
                table[i, used] = w, f
        return table

    pending = set(range(min(14, length)))
    ratios = [(0, 1)]*len(pending)
    results = [None]*len(pending)
    while pending:
        for p, q in {ratios[i] for i in pending}:
            table = optimize(p, q)
            for i in sorted(pending):
                if ratios[i] != (p, q):
                    continue
                w, f = table[i, 0]
                if w*q == p*(w+f):
                    results[i] = dict(wins=w, timeouts=f, ended=w+f,
                                      rate=w/(w+f) if w+f else None)
                    pending.remove(i)
                else:
                    ratios[i] = w, w+f
    blocks = [sum(v or 0 for v in profits[i:i+14]) for i in range(0, length-13, 14)]
    return dict(offsets=results, first_block=blocks[0] if blocks else None,
                below_target=sum(x < target for x in blocks), blocks=len(blocks),
                min_block=min(blocks, default=None))


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for period, _, start, end in PERIODS:
        plans = read(f"base_{period}_plans")
        if list(plans) != sorted(d for d in index["days"] if start <= d < end):
            return None
        days = {}
        for d in plans:
            day = get_day(d, index["days"])
            n, q = day.cutoff, day.q
            if not 1 < n < len(day.times) or day.times[n-1] >= 22*60 or day.times[n] >= 1439:
                print("Check local opening dates or reset clock", d)
                return None
            bid, spread = q.op[1:n+1], q.spread[:n]
            row = capacity(bid, spread)
            for extra in (20, 40):
                priced = capacity(bid, spread, extra, (4, 8, 16, 32))
                row.update({f"{k}_extra{extra}": value for k, value in priced.items()})
            days[d] = row
        results = {key: calendar(days, start, key) for key in next(iter(days.values()))}
        for key, result in results.items():
            print(period, key, result["offsets"][0], result["below_target"], flush=True)
        write("pass_capacity_"+period, dict(days=days, bounds=results))
    return True


if __name__ == "__main__":
    print(run())
