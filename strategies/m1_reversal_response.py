"""Frozen morning controls. Fixed 0.2 lot, long after a drop and at most one retry."""
import numpy as np

from .m1_execution import cut, order, stop_distance, valid
from .m1_idle_swing import run
from .m1_market import prefix


MODES = ("base", "early", "stop_bounce", "paper_bounce")


def first_drop(day):
    """The first move beyond half a percent must be downward."""
    t, q = day.times, day.q
    end = min(int(t.searchsorted(345)), day.cutoff)
    if end < 2:
        return None
    delta = q.close[:end-1]-int(q.op[0])
    hits = np.flatnonzero(np.abs(delta) > stop_distance(q.op[0]))
    if hits.size:
        k = int(hits[0])+1
        if delta[k-1] < 0 and t[k]-t[0] == k:
            return k
    return None


def insert_at(day, base, k):
    if k >= base[0][0]:
        return base
    tr = order(day, k, 1)
    if not valid(tr):
        return base
    deadline = min(int(day.times.searchsorted(345)), day.cutoff)
    if tr[4] >= deadline:
        tr = cut(tr, deadline)
    main = int(day.times[base[0][0]] < 360)
    if tr[4] >= base[main][0]:
        return None
    return (tr, *(t for t in base if t[0] > tr[4]))


def reentry(day, k, end):
    """Ignore the exit candle. Require a quarter-stop bounce off a new closing low."""
    q, t = day.q, day.times
    stop = min(int(t.searchsorted(345)), day.cutoff)
    prices = q.close[end+1:stop-1]
    r = stop_distance(q.op[0])
    hits = np.flatnonzero(4*(prices-np.minimum.accumulate(prices)) >= r)
    if hits.size:
        fill = end+2+int(hits[0])
        if t[fill]-t[k] == fill-k:
            return fill
    return None


def retry(day, seq, paper=None):
    k, _, _, _, end = seq[0][:5]
    fallback = paper if paper is not None else seq
    if end >= day.cutoff or day.times[end] >= 345:
        return fallback
    i = reentry(day, k, end)
    rest = paper if paper is not None else seq[1:]
    if i is None or i >= rest[0][0]:
        return fallback
    if reentry(prefix(day, i), k, end) != i:
        return None
    tail = insert_at(day, rest, i)
    if paper is not None:
        return tail
    return (seq[0], *tail) if tail else None


def alternatives(day, base, previous, modes):
    if any(m not in MODES for m in modes):
        return None
    plans = dict.fromkeys(modes, base)
    k = first_drop(day)
    if k is None or k >= base[0][0]:
        return plans
    if first_drop(prefix(day, k)) != k:
        return None
    seq = insert_at(day, base, k)
    if not seq:
        return None
    if seq is base:
        return plans
    if "early" in plans:
        plans["early"] = seq
    if "stop_bounce" in plans:
        plans["stop_bounce"] = retry(day, seq)
    if "paper_bounce" in plans:
        plans["paper_bounce"] = retry(day, seq, paper=base)
    return plans if all(plans.values()) else None


if __name__ == "__main__":
    print(run(choices=MODES, name="reversal", cross=True, planner=alternatives))
