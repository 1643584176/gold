"""Stop each M1 block when it has accumulated one prior session's mean hourly tick count."""
import csv
from collections import Counter, defaultdict, deque

import numpy as np

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, order, valid
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day, prefix
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


MODES = ("base", "clock", "price", "location", "prior", "same")


def ticks(day, index):
    f, pos = index[day.date]
    values = []
    with FILES[f].open("r", encoding="utf-8", newline="") as handle:
        handle.seek(pos)
        rows = csv.reader(handle)
        for stamp in day.q.stamps[:day.cutoff]:
            row = next(rows, None)
            if not row or row[0] != stamp or int(row[5]) < 0:
                return None
            values.append(int(row[5]))
    return np.asarray(values, dtype=np.int64)


def quota(values):
    return max(1, (60*int(values.sum())+len(values)-1)//len(values))


def block(day, weights, i, k, old):
    q = day.q
    change = int(q.close[k-1])-int(q.op[i])
    h, l, c = q.high[i:k], q.low[i:k], q.close[i:k]
    # Quote-weighted closing location is observable. It does not identify order flow.
    score = float(np.sum(weights[i:k]*(2*c-h-l)/np.maximum(h-l, 1)))
    return dict(start=i, k=k, price=int(np.sign(change)), location=int(np.sign(score)),
                prior=int(np.sign(int(q.close[i-1])-int(q.op[old]))) if old is not None else 0,
                ticks=int(weights[i:k].sum()), signal=q.stamps[k-1])


def scan(day, values, limit, fixed=False):
    past = deque(maxlen=4)
    rows = []
    start = count = 0
    n = min(len(values), len(day.q.close), day.cutoff-1)
    for i, weight in enumerate(values[:n].tolist()):
        if i and day.times[i]-day.times[i-1] != 1:
            start, count = i, 0
            past.clear()
        count += 1 if fixed else weight
        if count < (60 if fixed else limit):
            continue
        k = i+1
        if day.times[k]-day.times[i] == 1:
            rows.append(block(day, values, start, k, past[0] if len(past) == 4 else None))
        past.append(start)
        start, count = k, 0
    return rows


def side_for(row, mode):
    p, loc = row["price"], row["location"]
    if mode == "same":
        return p if p == loc else 0
    if p*loc != -1:
        return 0
    return p if mode == "clock" else row[mode]


def trades(day, rows, mode, guard=False):
    result = []
    for i, row in enumerate(rows):
        k, side = row["k"], side_for(row, mode)
        if (not side or (guard and day.times[k] < 360) or (result and k <= result[-1][4])):
            continue
        t = order(day, k, side)
        if not valid(t):
            continue
        # All paired choices expire on the same price reversal, subject to actual stops.
        for later in rows[i+1:]:
            if later["k"] > t[4]:
                break
            if later["price"] == -row["price"]:
                t = cut(t, later["k"])
                break
        result.append(t)
        if guard:
            break
    return tuple(result)


class Study:
    def __init__(self, source):
        self.source = source
        self.plans = defaultdict(dict)

    def __call__(self, day, base, distance):
        paths = dict(base=base)
        guards = dict(base=limited(day, base))
        counts = Counter()
        for mode in MODES[1:]:
            rows = self.source[day.date]["fixed" if mode == "clock" else "variable"]
            main, guard = (trades(day, rows, mode, g) for g in (False, True))
            if any(a[4] >= b[0] for a, b in zip(main, main[1:])):
                return None
            paths[mode], guards[mode] = main, guard
            counts[mode+"_empty"] += int(not main)
            for t in main+guard:
                self.plans[mode][day.q.stamps[t[0]]] = [t[1], t[3], day.q.stamps[t[4]]]
        return paths, dict.fromkeys(MODES, {}), guards, {}, counts


def freeze():
    idx = read("quote_index")["days"]
    warm = read("base_recent_scope")["warmup"][-1]
    past = ticks(get_day(warm, idx), idx)
    if past is None:
        return None
    source = {}
    for d, day in sessions().items():
        limit, values = quota(past), ticks(day, idx)
        if values is None:
            return None
        data = dict(limit=limit)
        for tag, fixed in (("fixed", True), ("variable", False)):
            rows = scan(day, values, limit, fixed)
            prior = deque(maxlen=4)
            for r in rows:
                i, k = r["start"], r["k"]
                if prior and day.times[i]-day.times[prior[-1]] != i-prior[-1]:
                    prior.clear()
                view = prefix(day, k)
                target = 60 if fixed else limit
                total = k-i if fixed else int(values[i:k].sum())
                last = 1 if fixed else int(values[k-1])
                if (total-last >= target or total < target or day.times[k]-day.times[i] != k-i
                        or block(view, values[:k], i, k, prior[0] if len(prior) == 4 else None) != r):
                    return None
                prior.append(i)
            data[tag] = rows
        source[d], past = data, values
    return write("activity_clock_recent_signals", dict(period=PERIOD, days=source))


def run():
    if not freeze():
        return None
    study = Study(read("activity_clock_recent_signals")["days"])
    label = replay((*PERIOD, 0), study="activity_clock", modes=MODES, builder=study)
    if not label:
        return None
    logs = read(label+"_trades")
    for m in MODES[1:]:
        if not logs[m]:
            return None
        for t in logs[m]:
            r = study.plans[m].get(t["entry"])
            if (not r or r[0] != t["side"] or
                    (t["ounces"] == 20 and (r[1] != t["stop"] or r[2] < t["exit"]))):
                return None
    return write(label+"_orders", study.plans)


if __name__ == "__main__":
    print(run())
