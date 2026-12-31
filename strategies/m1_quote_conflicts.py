"""First opposing signal against an older simulated fill, reconstructed at the prior close."""
from collections import Counter, defaultdict

import numpy as np

from .m1_fixed_clock import read, write
from .m1_profit_comparison import SOURCES
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


def status(day, i, j, side, price):
    """Price includes entry slippage. Mark at the available exit side, after fees."""
    q = day.q
    if day.times[j]-day.times[i] != j-i:
        return None
    marks = q.close[i:j+1]+(q.spread[i:j+1] if side == -1 else 0)
    pnl = side*(marks-price)-30
    best, now = int(pnl.max()), int(pnl[-1])
    group = "held" if now > 0 else "lost" if best > 0 else "never"
    return dict(group=group, peak=best, now=now, fresh_loss=bool(
        len(pnl) > 1 and pnl[-2] > 0 and now <= 0))


def events(day, rows):
    q = day.q
    by_time = {s: n for n, s in enumerate(q.stamps)}
    arrivals, departures = defaultdict(dict), defaultdict(set)
    for n, trade in enumerate(rows):
        i, j = by_time[trade["entry"]], by_time[trade["exit"]]
        arrivals[i][n] = (i, trade["side"], trade["price"])
        departures[j].add(n)
    active, used, records, counts = {}, set(), [], Counter()
    for k in sorted(set(arrivals) | set(departures)):
        # A fill exiting at the upcoming open k still existed at the close of k-1.
        # Do not use the new fill price, the exit reason or the future exit time.
        new = {s for _, s, _ in arrivals[k].values()}
        if new:
            older = {v for v in active.values() if v not in used and -v[1] in new}
            used.update(older)
            if older:
                counts["opposite"] += 1
                if len(new) != 1:
                    counts["ambiguous"] += 1
                else:
                    # One observation per timestamp, independent of the number of strategies.
                    i, side, price = max(older, key=lambda v: v[0])
                    past = status(day, i, k-1, side, price)
                    if past is None:
                        counts["history_gap"] += 1
                    else:
                        records.append(dict(day=day.date, stamp=q.stamps[k-1], j=k-1, side=side,
                                            entry=q.stamps[i], price=price, **past))
        active.update(arrivals[k])
        for n in departures[k]:
            active.pop(n, None)
    return records, counts


def run():
    daily = defaultdict(list)
    for name in SOURCES:
        for m, trades in read(name+"_recent_0_trades").items():
            if m == "base" and name != "pivot_race":
                continue
            for r in trades:
                if r["ounces"] == 20:
                    daily[r["entry"][:10]].append(r)
    result, counts = [], Counter()
    for d, day in sessions().items():
        rows, totals = events(day, daily[d])
        counts.update(totals)
        result.extend(rows)
    print(counts, Counter(r["group"] for r in result))
    return write("quote_conflicts_recent_frozen", dict(period=PERIOD, counts=counts, events=result))


if __name__ == "__main__":
    print(run())
