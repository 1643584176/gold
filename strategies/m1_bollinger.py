"""M1 close outside a 20-bar Bollinger band, exit on the moving average. Integer cents."""
from collections import Counter

import numpy as np

from .m1_accounts import limited
from .m1_execution import cut, order, valid
from .m1_revisit_replay import merge


N = 20
STOPS = (500, 200, 1000)
MODES = ("base", "solo", "combined")


def bands(c):
    """Compare squared distances to four population variances without rounding the SMA."""
    x = np.asarray(c, dtype=np.int64)
    sums = np.zeros(len(x), dtype=np.int64)
    outside = np.zeros(len(x), dtype=np.int8)
    if len(x) >= N:
        total = np.cumsum(np.r_[0, x])
        squares = np.cumsum(np.r_[0, x*x])
        mean = total[N:]-total[:-N]
        sums[N-1:] = mean
        diff = N*x[N-1:]-mean
        wide = diff*diff > 4*(N*(squares[N:]-squares[:-N])-mean*mean)
        outside[N-1:] = np.where(wide, np.sign(diff), 0)
    return sums, outside


def action(c):
    """Independent check using only the last closed prices."""
    x = [int(v) for v in c[-N:]]
    if len(x) != N:
        return 0
    total = sum(x)
    if (N*x[-1]-total)**2 <= 4*(N*sum(v*v for v in x)-total*total):
        return 0
    return 1 if N*x[-1] < total else -1


def crosses(day, outside):
    """Only a new crossing with two complete contiguous bands can enter at the next open."""
    for i in np.flatnonzero((outside[1:] != 0) & (outside[1:] != outside[:-1]))+1:
        i = int(i)
        k = i+1
        if i < N or k >= day.cutoff or day.times[k]-day.times[i-N] != N+1:
            continue
        yield k, -int(outside[i])


def entries(day):
    c = day.q.close[:day.cutoff]
    sums, outside = bands(c)
    delta = N*c-sums
    returns = {s: np.flatnonzero(s*delta >= 0) for s in (1, -1)}
    for k, side in crosses(day, outside):
        hits = returns[side]
        h = int(hits.searchsorted(k))
        j = int(hits[h])+1 if h < len(hits) else day.cutoff
        yield k, side, j, int(sums[k-1]), int(sums[j-1])


def fixed(day, k, side, distance):
    """Set stop from the actual bid/ask entry including slippage, before extra cost stresses."""
    q = day.q
    spread = int(q.spread[k-1])
    entry = int(q.op[k])+(spread if side > 0 else 0)+side*10
    stop = entry-side*distance
    anchor = int(q.close[k-1])+(spread if side < 0 else 0)
    tr = order(day, k, side, distance=side*(anchor-stop))
    return tr if valid(tr) else None


def plans(day, base, distance):
    additions, info, counts = [], {}, Counter()
    q = day.q
    for k, s, j, level, target in entries(day):
        counts["signals"] += 1
        if (action(q.close[k-N:k]) != s or action(q.close[k-N-1:k-1]) == s or
                level != int(q.close[k-N:k].sum())):
            return None
        tr = fixed(day, k, s, distance)
        if tr is None:
            counts["invalid"] += 1
            continue
        if j < day.cutoff and j <= tr[4]:
            if (target != int(q.close[j-N:j].sum()) or
                    s*(N*int(q.close[j-1])-target) < 0):
                return None
            # A scheduled opening exit beats any later intrabar stop in the same minute.
            tr = cut(tr, j)
            reason = "stop" if s*(int(tr[6][j])-tr[3]) <= 0 else "middle"
        else:
            reason = "stop" if tr[4] < day.cutoff else "close"
        if tr[3] != tr[2]-s*distance:
            return None
        key = q.stamps[k]
        info[key] = dict(reason=reason, end=q.stamps[tr[4]], signal=int(q.close[k-1]),
                         mean20=level, last20=target if reason == "middle" else None)
        additions.append((len(additions), tr))
    paths, tags = dict(base=base), dict(base={})
    for mode in ("solo", "combined"):
        paths[mode], tags[mode] = merge(day, base if mode == "combined" else (), additions)
    # A reduced standalone day must not depend on earlier occupancy or use a baseline fill.
    regular = next((t for _, t in additions if day.times[t[0]] >= 360), None)
    primary = dict.fromkeys(MODES, limited(day, base))
    primary["solo"] = (regular,) if regular is not None else ()
    return paths, tags, primary, info, counts
