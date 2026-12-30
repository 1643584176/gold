"""Recheck default fills against raw quotes and attribute realised round-trip costs."""
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

from .m1_accounts import local
from .m1_bollinger import N, STOPS
from .m1_fixed_clock import read, write
from .m1_market import get_day
from .m1_revisit_review import conflicts


ANCHOR = "2022-11-14T06:07:00+00:00"


def examples(events, index):
    """Find the two closest other dates by the signal close, SMA and lower band only."""
    by_time = {t["entry"]: t for t in events if t["side"] == 1 and "event" in t}
    if ANCHOR not in by_time:
        return []

    def levels(t):
        day = get_day(t["entry"][:10], index)
        i = day.q.stamps.index(t["entry"])
        c = day.q.close[i-N:i]
        return (int(c[-1]), float(c.mean()), float(c.mean()-2*c.std()))

    a = levels(by_time[ANCHOR])
    nearest = {}
    for key, t in by_time.items():
        if key[:10] == ANCHOR[:10]:
            continue
        bound = abs(t["signal"]-a[0])+abs(t["mean20"]/N-a[1])
        if len(nearest) == 2 and bound > max(nearest.values())[0]:
            continue
        b = levels(t)
        score = sum(abs(x-y) for x, y in zip(a, b))
        date = key[:10]
        if date not in nearest or (score, key, b) < nearest[date]:
            nearest[date] = (score, key, b)
        if len(nearest) > 2:
            del nearest[max(nearest, key=nearest.get)]
    return [dict(distance=score, levels=b, trade=by_time[key])
            for score, key, b in [(0, ANCHOR, a), *sorted(nearest.values())]]


def verify(day, t, i, j, distance, *, band_side=None):
    q, s = day.q, t["side"]
    inward = s if band_side is None else band_side
    if not 0 < i <= j <= day.cutoff or t["ounces"] != 20:
        return None
    opening = int(q.op[i])+(int(q.spread[i-1]) if s == 1 else 0)
    if opening+s*10 != t["price"] or t["price"]-s*distance != t["stop"]:
        return None
    if i <= N or day.times[i]-day.times[i-1-N] != N+1:
        return None
    for end in (i-1, i):
        c = q.close[end-N:end]
        x = inward*(c[-1]-float(c.mean()))
        outside = x < -2*float(c.std())-1e-7
        if outside != (end == i):
            return None
    if t["mean20"] != int(c.sum()) or t["signal"] != int(c[-1]):
        return None
    # Stop is checked throughout the entry bar and before any later closing signal.
    bad = q.low[i:j+1] if s > 0 else q.high[i:j+1]+q.spread[i-1:j]
    if np.any(s*(bad[:-1]-t["stop"]) <= 0):
        return None
    exit_open = int(q.op[j])+(int(q.spread[j-1]) if s < 0 else 0)
    mark = exit_open
    if j > i:
        sums = np.convolve(q.close[i-N+1:j], np.ones(N, dtype=np.int64), "valid")
        hit = np.flatnonzero(inward*(N*q.close[i:j]-sums) >= 0)
        if hit.size and i+int(hit[0])+1 < j:
            return None
    if t["event"] == "stop":
        if j == day.cutoff or s*(bad[-1]-t["stop"]) > 0:
            return None
        if s*(exit_open-t["stop"]) > 0:
            if j > i and hit.size:
                return None
            mark = t["stop"]
    elif t["event"] == "middle":
        if j == i or not hit.size or t["last20"] != int(sums[-1]) or j >= day.cutoff:
            return None
    elif t["event"] == "close" and j != day.cutoff:
        return None
    if t["fill"] != mark-s*10 or t["pnl"] != (s*(t["fill"]-t["price"])-20)*20:
        return None
    spread = int(q.spread[i-1 if s > 0 else j-1])
    return (spread+40)*20


def review(args):
    period, stop = args
    name = f"bollinger_{period}_{stop}"
    idx = read("quote_index")["days"]
    trades = read(name+"_trades")
    result = dict(conflicts=conflicts(trades["base"], trades["combined"]))
    data = defaultdict(list)
    for m in ("solo", "combined"):
        ts = trades[m]
        if any(t["exit"] >= u["entry"] for t, u in zip(ts, ts[1:])):
            return None
        result[m] = Counter()
        for t in ts:
            if "event" in t:
                data[t["entry"][:10]].append((m, t))
            elif m == "solo" and t["ounces"] == 20:
                return None
    for d, rows in data.items():
        day = get_day(d, idx)
        loc = {v: i for i, v in enumerate(day.q.stamps)}
        for m, t in rows:
            i, j = loc[t["entry"]], loc[t["exit"]]
            cost = verify(day, t, i, j, stop)
            if cost is None:
                print("Bollinger fill mismatch", name, m, t, flush=True)
                return None
            a, event, pnl = result[m], t["event"], t["pnl"]
            a["n"] += 1
            a[event] += 1
            a[event+"_net"] += pnl
            a["net"] += pnl
            a["cost"] += cost
            a["win"] += int(pnl > 0)
            a["gross"] += pnl+cost
            a["gaps"] += int(np.count_nonzero(np.diff(day.times[i:j+1]) != 1))
            a["midnight"] += int(local(t["entry"]) != local(t["exit"]))
            if event == "middle":
                a["middle_loss"] += int(pnl < 0)
                a["middle_below_entry"] += int(t["side"]*(t["last20"]-N*t["price"]) < 0)
                a["middle_cost_flip"] += int(pnl < 0 < pnl+cost)
                a["middle_quote_loss"] += int(pnl+cost < 0)
    if period == "main" and stop == 500:
        result["examples"] = examples(trades["solo"], idx)
    write(name+"_review", result)
    return name


def run():
    with Pool(6) as pool:
        return pool.map(review, [(p, stop) for p in ("early", "main") for stop in STOPS])


if __name__ == "__main__":
    print(run())
