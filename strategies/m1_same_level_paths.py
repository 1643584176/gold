"""Pair visits to one support by their observed closes, then reveal the later M1 paths."""
from collections import defaultdict

import numpy as np

from .m1_cost_turns import signals
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day, prefix


def approach(day, price, unit):
    """Only the first closing breach from above in each session is comparable."""
    c = day.q.close[:day.cutoff]
    hits = np.flatnonzero(c <= price)
    if not hits.size or day.q.op[0] <= price:
        return None
    k = int(hits[0])
    start = np.flatnonzero(c[:k] >= price+unit)
    if not start.size:
        return None
    j = int(start[-1])
    if day.times[k]-day.times[j] != k-j:
        return None
    return dict(date=day.date, start=j, bar=k, close=int(c[k]), stamp=day.q.stamps[k],
                path=c[j:k+1].tolist())


def match(events, index):
    """Keep following each original line through day five, even after its first visit."""
    days = sorted(events)
    watch = defaultdict(list)
    for i, d in enumerate(days):
        for r in events[d]["events"]:
            if r["side"] != 1 or r["age"] >= 5:
                continue
            for date in days[i:i+6-r["age"]]:
                watch[date].append((r["origin"], r["price"], r["unit"], d))
    first, pairs = {}, []
    for d in sorted(watch):
        day = get_day(d, index)
        for origin, price, unit, initial in watch[d]:
            obs = approach(day, price, unit)
            if obs is None:
                continue
            if obs != approach(prefix(day, obs["bar"]+1), price, unit):
                return None
            key = origin, price
            if d == initial:
                first[key] = obs
            elif key in first:
                prior = first[key]
                pairs.append(dict(origin=origin, price=price, unit=unit, visits=[prior, obs],
                                  delta=abs(prior["close"]-obs["close"]),
                                  depth=price-min(prior["close"], obs["close"])))
    return sorted(pairs, key=lambda x: (x["delta"], x["depth"], x["origin"],
                                       x["visits"][1]["date"]))


def reveal(day, visit, price, unit):
    """Stop on a missing minute, the session limit or a full displacement from the line."""
    k = visit["bar"]
    c = day.q.close
    end, reason = k, "cutoff"
    for i in range(k+1, day.cutoff):
        if day.times[i] != day.times[i-1]+1:
            reason = "gap"
            break
        end = i
        if abs(int(c[i])-price) >= unit:
            reason = "upper" if c[i] > price else "lower"
            break
    turns = signals(prefix(day, end+1))
    up = next((i for i in range(k+1, end+1) if turns.get(i) == 1), None)
    down = next((i for i in range(up+1, end+1) if turns.get(i) == -1), None) if up else None
    record = dict(reason=reason, last=day.q.stamps[end], path=c[k+1:end+1].tolist())
    if down is not None:
        low = k+int(c[k:up+1].argmin())
        high = up+int(c[up:down+1].argmax())
        below = next((i for i in range(down, end+1) if c[i] < c[low]), None)
        record.update(trough=low-k, peak=high-k, up=up-k, down=down-k,
                      lower=below-k if below else None)
    return record


def run():
    idx = read("quote_index")
    if idx["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    index = idx["days"]
    pairs = match(read("revisit_main_events"), index)
    if not pairs:
        return None
    # The ranking is frozen before loading either continuation. The runner-up is a contrast.
    examples = []
    for pair in pairs[:2]:
        paths = [reveal(get_day(v["date"], index), v, pair["price"], pair["unit"])
                 for v in pair["visits"]]
        examples.append(dict(pair=pair, after=paths))
    return write("same_level_paths_main", dict(pairs=pairs, examples=examples))


if __name__ == "__main__":
    print(run())
