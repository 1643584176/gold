"""Price-only upper bounds for entries at the first open after a directional change."""
from collections import deque

import numpy as np

from .m1_clock_replay import PERIODS
from .m1_directional import changes, threshold
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day
from .m1_pass_capacity import calendar, unlimited
from .m1_setup import span


def confirmations(day, unit):
    """Index 0 represents the second quote of the session. Never enter at liquidation."""
    end = day.cutoff
    directions = [0]*end
    cuts = [0, *(np.flatnonzero(np.diff(day.times[:end]) != 1)+1).tolist(), end]
    for a, z in zip(cuts, cuts[1:]):
        prices = day.q.close[a:z].tolist()
        for pivot, b, side in changes(prices, unit):
            if b+1 == len(prices):
                continue
            if list(changes(prices[:b+1], unit))[-1] != (pivot, b, side):
                return None
            directions[a+b] = side
    return directions


def bounds(day, directions):
    bid = day.q.op[1:day.cutoff+1]
    spread = day.q.spread[:day.cutoff]
    row = {}
    for mode, mask in (("follow", directions), ("fade", [-v for v in directions]),
                       ("either", [2*abs(v) for v in directions])):
        for extra in (0, 20, 40):
            buy, sell = bid+spread+20+extra//2, bid-20-extra//2
            row[f"{mode}_{extra}"] = 20*unlimited(buy, sell, mask)
    return row


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for period, warmup, start, end in PERIODS:
        scale = read(f"base_{period}_scale")
        free = read(f"pass_capacity_{period}")["days"]
        days, counts, history = {}, {}, deque(maxlen=20)
        for d in sorted(index["days"]):
            if not warmup <= d < end:
                continue
            day = get_day(d, index["days"])
            if d >= start:
                unit = threshold(history)
                if len(history) != 20 or unit != scale[d]["unit"]:
                    return None
                directions = confirmations(day, unit)
                if not directions:
                    return None
                counts[d] = sum(map(abs, directions))
                row = bounds(day, directions)
                for extra in (0, 20, 40):
                    key = f"unlimited_extra{extra}" if extra else "unlimited"
                    if not (max(row[f"follow_{extra}"], row[f"fade_{extra}"])
                            <= row[f"either_{extra}"] <= free[d][key]):
                        return None
                days[d] = row
            history.append(span(day))
        if list(days) != list(free):
            return None
        results = {key: calendar(days, start, key) for key in next(iter(days.values()))}
        for key, result in results.items():
            print(period, sum(counts.values()), key, result["offsets"][0], flush=True)
        write("confirmation_capacity_"+period, dict(days=days, counts=counts, bounds=results))
    return True


if __name__ == "__main__":
    print(run())
