"""Closed-quote changes in direction after spread, slippage and fees. No order selection."""
from collections import Counter

import numpy as np

from .m1_clock_replay import PERIODS
from .m1_confirmation_capacity import bounds
from .m1_directional import changes
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day
from .m1_pass_capacity import calendar


def turns(bid, spread):
    """Reset both extremes on a turn. Later turns must alternate within a quote run."""
    low, high, side = None, None, 0
    for i, (p, s) in enumerate(zip(bid, spread, strict=True)):
        buy, sell = p+s+20, p-20
        if low is not None and side != 1 and sell > low:
            side = 1
        elif high is not None and side != -1 and buy < high:
            side = -1
        else:
            low = buy if low is None else min(low, buy)
            high = sell if high is None else max(high, sell)
            continue
        low, high = buy, sell
        yield i, side


def segments(day):
    n = min(day.cutoff, len(day.q.close))
    cuts = [0, *(np.flatnonzero(np.diff(day.times[:n]) != 1)+1).tolist(), n]
    return zip(cuts, cuts[1:])


def signals(day):
    """Store the signal bar, not the next open. Omit a gap or liquidation entry."""
    out = {}
    for a, z in segments(day):
        for j, side in turns(day.q.close[a:z].tolist(), day.q.spread[a:z].tolist()):
            b = a+j
            if b+1 < day.cutoff and b+1 < len(day.times) and day.times[b+1] == day.times[b]+1:
                out[b] = side
    return out


def verify(day, found):
    """Independent check of the first eligible bar using truncated extrema."""
    for a, z in segments(day):
        if z-a < 2:
            continue
        buy = day.q.close[a:z]+day.q.spread[a:z]+20
        sell = day.q.close[a:z]-20
        start = side = 0
        for j in range(1, z-a-1):
            d = found.get(a+j, 0)
            if side != 1 and sell[j] > buy[start:j].min():
                expected = 1
            elif side != -1 and buy[j] < sell[start:j].max():
                expected = -1
            else:
                expected = 0
            if d != expected:
                return False
            if d:
                start, side = j, d
    return True


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for period, _, start, end in PERIODS:
        levels = read(f"base_{period}_scale")
        free = read(f"pass_capacity_{period}")["days"]
        daily, counts, totals = {}, {}, Counter()
        if list(levels) != sorted(d for d in index["days"] if start <= d < end):
            return None
        for d, level in levels.items():
            day = get_day(d, index["days"])
            new = signals(day)
            if not verify(day, new):
                print("Price confirmation mismatch", d)
                return None
            old = {a+j: side for a, z in segments(day)
                   for _, j, side in changes(day.q.close[a:z-1].tolist(), level["unit"])}
            counts[d] = dict(old=len(old), new=len(new), shared=len(old.items() & new.items()),
                             added_day=int(bool(new) and not old), lost_day=int(bool(old) and not new))
            totals.update(counts[d])
            mask = [new.get(j, 0) for j in range(day.cutoff)]
            row = bounds(day, mask)
            for extra in (0, 20, 40):
                key = f"unlimited_extra{extra}" if extra else "unlimited"
                if not (max(row[f"follow_{extra}"], row[f"fade_{extra}"])
                        <= row[f"either_{extra}"] <= free[d][key]):
                    return None
            daily[d] = row
        result = {key: calendar(daily, start, key) for key in row}
        print(period, totals, {k: v["offsets"][0] for k, v in result.items()}, flush=True)
        write(f"cost_turns_{period}", dict(days=daily, counts=counts, totals=totals, bounds=result))
    return True


if __name__ == "__main__":
    print(run())
