"""Reconcile new default fills against raw minute prices and previously uncovered starts."""
from collections import Counter, defaultdict
from statistics import median

import numpy as np

from .m1_accounts import local
from .m1_fixed_clock import read, write
from .m1_market import CUTOFF_MINUTE, get_day
from .m1_recent import PERIOD
from .m1_walk_direction import Online, features, consensus


STUDIES = ("walk_direction", "walk_split", "walk_lag", "walk_policy", "activity_clock")


def signals(day, model, data, split):
    weights = model.weights()
    if weights is None:
        return Counter()
    x, scale, valid = data
    price = (x@weights)*scale[None, :, None]
    if split:
        price[:, day.times[1:len(x)+1]+60 >= CUTOFF_MINUTE, 1] = 0
    both = consensus(price, 0)
    paid = consensus(price, day.q.spread[:len(x), None]+40)
    return Counter(opposing=int(np.sum(valid & (both[:, 0]*both[:, 1] < 0))),
                   opposing_paid=int(np.sum(valid & (paid[:, 0]*paid[:, 1] < 0))))


def verify(day, rows, risk):
    lookup = {t: i for i, t in enumerate(day.q.stamps)}
    q = day.q
    starts = {}
    for key, balance, t in rows:
        k, j = lookup[t["entry"]], lookup[t["exit"]]
        side, oz, stop = t["side"], t["ounces"], t["stop"]
        if (day.times[k]-day.times[k-1] != 1 or j < k or j > day.cutoff or
                t["price"] != q.op[k]+(q.spread[k-1] if side > 0 else 0)+10*side):
            return False
        adverse = q.low[k:j+1] if side > 0 else q.high[k:j+1]+q.spread[k-1:j]
        out = int(q.op[j])+(int(q.spread[j-1]) if side < 0 else 0)
        if stop is not None and np.any(side*(adverse[:-1]-stop) <= 0):
            return False
        if t["fill"] != out-10*side:
            if (stop is None or t["fill"] != stop-10*side or side*(out-stop) <= 0
                    or side*(adverse[-1]-stop) > 0):
                return False
        equity = balance+(side*(adverse-t["price"])-10)*oz
        equity[-1] = min(t["balance"], balance+(side*(out-t["price"])-10)*oz)
        a = risk[key]
        a[0] += int(np.sum(np.diff(day.times[k:j+1]) != 1))
        a[2] = min(a[2], int(equity.min()))
        d = local(t["entry"])
        opening = starts.setdefault((key, d), balance)
        if d != local(t["exit"]):
            split = next(i for i in range(k+1, j+1) if local(q.stamps[i]) != d)-k
            a[1] = max(a[1], opening-int(equity[:split].min()))
            equity = equity[split:]
            opening = balance
        a[1] = max(a[1], opening-int(equity.min()))
    return True


def run():
    idx = read("quote_index")["days"]
    old = read("pass_review_recent")["overlap"]
    missed = set(old["missed"])
    universe = missed | set(old["covered"])
    by_day, risk, stats, out = defaultdict(list), {}, {}, {}
    hits = set()
    for tag in STUDIES:
        name = tag+"_recent_0_"
        books, logs, report, windows = [read(name+k) for k in ("books", "trades", "summary", "windows")]
        for m, seq in logs.items():
            if m == "base" and tag != STUDIES[0]:
                continue
            key = tag+"_"+m
            risk[key] = [0, 0, 10000000]
            stats[key] = report[m+"-0-0"]
            a, counts, _, _, peaks, _ = books[m+"-0-0"]
            cursor = 0
            if any(x["exit"] >= y["entry"] for x, y in zip(seq, seq[1:])):
                return None
            for row, n in zip(a, counts, strict=True):
                fills = seq[cursor:cursor+row[7]]
                cursor += row[7]
                if (len({local(t["entry"]) for t in fills}) != n or
                        (row[2] == "target_reached" and (n < 4 or row[3] < 1000000))):
                    return None
                balance = 10000000
                for t in fills:
                    if (not row[0] <= t["entry"] <= t["exit"] <= row[1] or
                            (t["side"]*(t["fill"]-t["price"])-20)*t["ounces"] != t["pnl"]):
                        return None
                    by_day[t["entry"][:10]].append((key, balance, t))
                    balance += t["pnl"]
                    if balance != t["balance"]:
                        return None
                if balance-10000000 != row[3]:
                    return None
            if cursor != len(seq) or {r[0] for r in windows[m]} != universe:
                return None
            wins = {r[0] for r in windows[m] if r[2] == "target_reached"}
            if m != "base":
                hits.update(wins)
            done = [i for i, r in enumerate(a) if r[2] != "pending"]
            out[key] = dict(trades=cursor, days=len({t["entry"][:10] for t in seq}),
                            short_days=sum(counts[i] < 4 for i in done),
                            best_net=max(a[i][3] for i in done), best_peak=max(peaks[i] for i in done),
                            median_net=median(a[i][3] for i in done), new_starts=sorted(wins & missed))
    models = [Online(), Online(True)]
    frequency = [Counter(), Counter()]
    scope = read("base_recent_scope")
    for d in scope["warmup"]+list(read("base_recent_plans")):
        day = get_day(d, idx)
        if not verify(day, by_day.pop(d, []), risk):
            return None
        data = features(day)
        for i, model in enumerate(models):
            frequency[i].update(signals(day, model, data, i))
            if not model.learn(day, data):
                return None
    if by_day:
        return None
    for key, values in risk.items():
        if values != [stats[key][k] for k in ("gaps", "daily", "minimum")]:
            print("Risk check", key, values)
            return None
    print("Reconciled", len(out), len(hits), len(hits & missed), frequency)
    return write("walk_review_recent", dict(period=PERIOD, summary=out, wins=sorted(hits),
                                            new=sorted(hits & missed), conflicts=frequency))


if __name__ == "__main__":
    print(run())
