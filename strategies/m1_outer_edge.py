"""Follow every fresh band crossing through its first return and next test, in cents."""
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

from .m1_bollinger import N, action, bands
from .m1_clock_replay import PERIODS
from .m1_cost_turns import segments
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day
from .m1_staged_basis import exposed


def frozen(price, side, total, variance):
    """Compare a close with the signed *initial* outer band, including exact touches."""
    gap = side*(N*price-total)
    if gap > 0:
        return 1
    diff = 4*variance-gap*gap
    return int(diff > 0)-int(diff < 0)


def window(c, i):
    prices = c[i-N+1:i+1]
    total = sum(prices)
    return total, N*sum(v*v for v in prices)-total*total


def point(c, i, s, sums, half):
    return dict(i=i, price=c[i], mean20=sums[i], half=half[i],
                edge=sums[i]/N-s*half[i])


def follow(c, i, end, s, sums, half, outside):
    """Resolve one chain until a strict same-side repeat, the midline, or end of data."""
    total, variance = window(c, i)
    start = point(c, i, s, sums, half)
    start["depth"] = s*(start["edge"]-c[i])
    row = dict(side=s, first=start, route="unreturned")
    r = i+1
    while r < end and outside[r] == -s:
        r += 1
    if r == end:
        return row
    far = min(c[i:r]) if s > 0 else max(c[i:r])
    back = point(c, r, s, sums, half)
    move = s*(c[r]-c[i])
    crossed = frozen(c[r], s, total, variance)
    state = ("restored" if crossed > 0 else "touch" if crossed == 0 else
             "partial" if move > 0 else "flat" if move == 0 else "worse")
    back.update(state=state, move=move, bounce=s*(c[r]-far),
                mid_shift20=s*(total-sums[r]), expansion=half[r]-half[i])
    row.update(back=back, far=far, route="waiting")
    # A jump beyond the other band crossed the mean but never closed inside the bands.
    if outside[r] == s:
        row["route"] = "jump"
        return row
    for j in range(r, end):
        if s*(N*c[j]-sums[j]) >= 0:
            row.update(route="middle", middle=j)
            break
        if outside[j] != -s:
            continue
        high = max(c[r:j]) if s > 0 else min(c[r:j])
        low = min(c[r:j+1]) if s > 0 else max(c[r:j+1])
        again = point(c, j, s, sums, half)
        again.update(vs_far=s*(c[j]-far), vs_first=s*(c[j]-c[i]),
                     vs_back=s*(c[j]-c[r]), kept=s*(low-c[i]) > 0,
                     ever=frozen(high, s, total, variance) > 0)
        row.update(route="repeat", second=again)
        break
    return row


def branch(row):
    """Known on the second outside close. No future reversal or outcome is required."""
    if row["route"] != "repeat":
        return None
    b = row["second"]
    if not b["ever"] and b["vs_far"] < 0:
        return "drive"
    if row["back"]["state"] == "restored" and b["kept"]:
        return "bounce"
    return None


def observe(day, trades=()):
    n = min(len(day.q.close), day.cutoff)
    x = day.q.close[:n]
    sums, outside = bands(x)
    c, flags, totals = x.tolist(), outside.tolist(), sums.tolist()
    squares = np.cumsum(np.r_[0, x*x])
    half = [0.0]*n
    if n >= N:
        half[N-1:] = (2*np.sqrt(N*(squares[N:]-squares[:-N])-sums[N-1:]**2)/N).tolist()
    rows = []
    for a, z in segments(day):
        linked = {}
        for i in range(a+N, z):
            if not flags[i] or flags[i] == flags[i-1]:
                continue
            s = -flags[i]
            row = follow(c, i, z, s, totals, half, flags)
            if action(c[i-N+1:i+1]) != s or action(c[i-N:i]) == s:
                return None
            # Re-run every transition on a truncated path, including candidates that fail.
            for phase in ("back", "second"):
                if phase not in row:
                    continue
                j = row[phase]["i"]
                partial = follow(c, i, j+1, s, totals, half, flags)
                if partial.get(phase) != row[phase] or (phase == "second" and partial != row):
                    return None
            if row["route"] == "repeat":
                j = row["second"]["i"]
                if j in linked or action(c[j-N+1:j+1]) != s:
                    return None
                linked[j] = linked.get(i, 1)+1
            row.update(rank=linked.get(i, 1), end=z, limit="gap" if z < n else "cutoff")
            for phase in ("first", "back", "second"):
                if phase in row:
                    v = row[phase]
                    v["stamp"] = day.q.stamps[v["i"]]
                    v["position"] = exposed(trades, v["stamp"], s)
            rows.append(row)
    return rows


def equal(day, row, unit):
    result = {}
    for phase in ("first", "back", "second"):
        if phase not in row:
            continue
        x = row[phase]
        j = x["i"]+1
        delta = row["side"]*(day.q.close[j:row["end"]]-x["price"])
        hits = np.flatnonzero(np.abs(delta) >= unit)
        if hits.size:
            index = int(hits[0])
            result[phase] = ["in" if delta[index] > 0 else "out", j+index, int(delta[index])]
        else:
            result[phase] = [row["limit"], row["end"]-1, None]
    return result


def extract(period):
    idx = read("quote_index")
    if idx["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    scale = read(f"base_{period}_scale")
    logs = defaultdict(list)
    for t in read(f"base_{period}_trades"):
        logs[t["entry"][:10]].append(t)
    data, outcomes, stats = {}, {}, Counter()
    for d, info in scale.items():
        day = get_day(d, idx["days"])
        rows = observe(day, logs[d])
        if rows is None:
            print("Band mismatch", period, d, flush=True)
            return None
        data[d] = rows
        stats.update(branch(r) or "other" for r in rows)
        outcomes[d] = [equal(day, r, info["unit"]) for r in rows]
    print(period, stats, flush=True)
    write(f"outer_{period}_paths", data)
    write(f"outer_{period}_outcomes", outcomes)
    return period


if __name__ == "__main__":
    with Pool(2) as pool:
        print(pool.map(extract, [p[0] for p in PERIODS]))
