"""Attribution of missed intraday moves. Hindsight data never enters a planner."""
from collections import Counter, defaultdict
from datetime import date, timedelta

import numpy as np

from .m1_fixed_clock import read, write
from .m1_pass_capacity import unlimited
from .m1_profit_comparison import SOURCES
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


def legs(buy, sell):
    """Backtrack the optimal non-overlapping swings. Fill at opens with costs on both sides."""
    cash = 0
    long = short = -10**12
    i = j = -1
    path = []
    for k, (ask, bid) in enumerate(zip(buy.tolist(), sell.tolist(), strict=True)):
        value = max(cash, long+bid, short-ask)
        trade = None
        if value > cash:
            trade = (i, 1, bid-buy[i]) if long+bid == value else (j, -1, sell[j]-ask)
        path.append(trade)
        cash = value
        if cash-ask > long:
            long, i = cash-ask, k
        if cash+bid > short:
            short, j = cash+bid, k
    selected = []
    k = len(path)-1
    while k > 0:
        if path[k] is None:
            k -= 1
            continue
        i, side, net = path[k]
        selected.append((i, k, side, int(net)))
        k = i
    return selected[::-1]


def exposure(day, records):
    n, q = day.cutoff, day.q
    idx = {s: i for i, s in enumerate(q.stamps)}
    end = {side: np.zeros(n, dtype=int) for side in (1, -1)}
    for t in records:
        i, j, side = idx[t["entry"]], idx[t["exit"]], t["side"]
        # Exposures are measured immediately after each open. Include intrabar stop exits.
        price = int(q.op[j])+(int(q.spread[j-1]) if side < 0 else 0)
        j += int(t["fill"] != price-side*10)
        end[side][i] = max(end[side][i], j)
    return {s: np.maximum.accumulate(values) for s, values in end.items()}


def classify(end, i, j, side):
    if end[side][i] >= j:
        return "through"
    if end[side][i] > i:
        return "early_exit"
    return "opposite_only" if end[-side][i] > i else "idle"


def analyze(day, records):
    end = exposure(day, records)
    q, n = day.q, day.cutoff
    idx = np.arange(1, n)
    valid = (np.diff(day.times[:n]) == 1) & (np.diff(day.times[1:n+1]) == 1)
    flat = valid & (end[1][1:] <= idx) & (end[-1][1:] <= idx)
    both = valid & (end[1][1:] > idx) & (end[-1][1:] > idx)
    counts = Counter(minutes=int(valid.sum()), idle_minutes=int(flat.sum()),
                     opposite_positions=int(both.sum()))
    examples = {}
    cuts = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for left, right in cuts.reshape(-1, 2):
        start = int(left)+1
        stop = int(right)+2
        sell = q.op[start:stop]-20
        buy = sell+q.spread[start-1:stop-1]+40
        moves = legs(buy, sell)
        if sum(r[-1] for r in moves) != unlimited(buy, sell):
            return None
        for a, b, s, net in moves:
            i, j = start+a, start+b
            label = classify(end, i, j, s)
            if both[i-1]:
                counts["both_net"] += 20*net
            counts[label+"_legs"] += 1
            counts[label+"_net"] += 20*net
            if net > examples.get(label, {}).get("net", 0):
                examples[label] = dict(entry=q.stamps[i], exit=q.stamps[j], side=s, net=net)
    return dict(counts=counts, examples=examples)


def run():
    source = read("pass_review_recent")
    logs = defaultdict(list)
    for study in SOURCES:
        for m, rows in read(study+"_recent_0_trades").items():
            if m == "base" and study != "pivot_race":
                continue
            for t in rows:
                logs[t["entry"][:10]].append(t)
    days = sessions()
    results = {d: analyze(day, logs[d]) for d, day in days.items()}
    if not all(results.values()) or tuple(source["period"]) != PERIOD:
        return None
    totals = Counter()
    for z in results.values():
        totals.update(z["counts"])
    windows = {}
    for group in ("covered", "missed"):
        stats = Counter()
        for stamp in source["overlap"][group]:
            begin = date.fromisoformat(stamp[:10])
            for i in range(14):
                d = (begin+timedelta(days=i)).isoformat()
                if d in results:
                    stats.update(results[d]["counts"])
        windows[group] = stats
    print(totals, windows)
    return write("exposure_union_recent", dict(period=PERIOD, days=results,
                                               totals=totals, rolling=windows))


if __name__ == "__main__":
    print(run())
