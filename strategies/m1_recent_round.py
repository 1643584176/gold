"""First profitable crossing of a whole hundred, then a return through it."""
from collections import Counter
from time import perf_counter

import numpy as np

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, net
from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_recent import PERIOD


MODES = ("base", "back", "cost", "mid")


def boundary(price, side, offset):
    """Closest level strictly ahead of the signal close, integer cents."""
    return offset+side*((side*(int(price)-offset)//10000+1)*10000)


def observe(view, k, side, entry, offset):
    """All indices are completed bars. Neither the stop bar nor the pending open is read."""
    q = view.q
    level = boundary(q.close[k-1], side, offset)
    distance = side*(q.close[k:]-level)
    mark = side*(q.close[k:]+(q.spread[k:] if side < 0 else 0)-entry)-30
    first = np.flatnonzero(distance > 0)
    if not first.size or mark[first[0]] <= 0:
        return None
    a = int(first[0])
    returns = np.flatnonzero(distance[a+1:] <= 0)
    if not returns.size:
        return None
    b = a+1+int(returns[0])
    extreme = int(distance[a:b].max())
    new = np.flatnonzero((distance[b:] > extreme) | (mark[b:] <= 0))
    j = b+int(new[0]) if new.size else None
    cost = k+j if j is not None and distance[j] <= extreme else None
    return level, k+a, k+b, level+side*extreme, cost


def verify(view, k, side, entry, offset, wait):
    """Replay the rule on a truncated stream, one completed bar at a time."""
    q = view.q
    line = boundary(q.close[k-1], side, offset)
    peak = None
    back = False
    for j in range(k, len(q.close)):
        price = int(q.close[j])
        signed = side*(price-line)
        positive = side*(price+(int(q.spread[j]) if side < 0 else 0)-entry) > 30
        if not back and signed > 0:
            if peak is None and not positive:
                return None
            peak = max(peak or 0, signed)
        elif peak is not None:
            back = True
            if signed > peak:
                return None
            if not wait or not positive:
                return j
    return None


class Reclaim:
    def __init__(self):
        self.events = {m: {} for m in MODES[1:]}

    def __call__(self, day, base, distance):
        pos = int(day.times[base[0][0]] < 360)
        trade = base[pos]
        k, side, entry, _, end = trade[:5]
        paths = dict.fromkeys(MODES, base)
        primary = dict.fromkeys(MODES, limited(day, base))
        counts = Counter()
        q = day.q
        if end <= k:
            return paths, dict.fromkeys(MODES, {}), primary, {}, counts
        view = prefix(day, end)
        for offset, modes in ((0, ("back", "cost")), (5000, ("mid",))):
            hit = observe(view, k, side, entry, offset)
            for mode in modes:
                wait = mode != "back"
                j = hit[4 if wait else 2] if hit else None
                if verify(view, k, side, entry, offset, wait) != j:
                    return None
                if j is None or j+1 >= day.cutoff or day.times[j+1]-day.times[k] != j+1-k:
                    continue
                if verify(prefix(day, j+1), k, side, entry, offset, wait) != j:
                    return None
                exit_trade = cut(trade, j+1)
                paths[mode] = base[:pos]+(exit_trade,)
                counts[mode] += 1
                self.events[mode][day.date] = dict(entry=q.stamps[k], side=side, level=hit[0],
                    crossed=q.stamps[hit[1]], returned=q.stamps[hit[2]], extreme=hit[3],
                    signal=q.stamps[j], exit=q.stamps[j+1], pnl=net(exit_trade))
        return paths, dict.fromkeys(MODES, {}), primary, {}, counts


def run():
    t = perf_counter()
    builder = Reclaim()
    name = replay((*PERIOD, 0), study="round", modes=MODES, builder=builder)
    if not name:
        return None
    logs, executed = read(name+"_trades"), {}
    for mode, events in builder.events.items():
        dates = []
        for tr in logs[mode]:
            d = tr["entry"][:10]
            event = events.get(d)
            if (event and tr["ounces"] == 20 and tr["entry"] == event["entry"]
                    and tr["exit"] == event["exit"] and tr["pnl"] == event["pnl"]):
                dates.append(d)
        if not dates:
            return None
        executed[mode] = dates
        print(mode, len(dates), "/", len(events))
    print("seconds", perf_counter()-t)
    return write(name+"_events", dict(period=PERIOD, planned=builder.events, actual=executed))


if __name__ == "__main__":
    print(run())
