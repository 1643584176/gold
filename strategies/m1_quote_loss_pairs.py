"""Blindly pair comparable underwater observations. Integer prices in cents/oz."""
from collections import Counter, defaultdict

import numpy as np

from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_quote_separation import before, first_break
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


LIMITS = dict(loss=20, tight=10, clock=120, vol_ratio=1.25)
FROZEN = "quote_loss_pairs_recent_frozen"


def eligible(pairs, days):
    """Recreate the earlier disjoint sample. Future clocks only check coverage."""
    last = {}
    for pair in sorted(pairs, key=lambda p: p["b"]["stamp"]):
        row = pair["b"]
        d, j = row["day"], row["j"]
        day = days[d]
        if j+16 > day.cutoff or day.times[j+16]-day.times[j] != 16:
            continue
        h, s = first_break(prefix(day, j+16), row)
        if h >= 15 or j-15 <= last.get(d, -1):
            continue
        k = j+h+1
        last[d] = k+60
        if k+60 > day.cutoff or k+60 >= len(day.q.op) or day.times[k+60]-day.times[k] != 60:
            continue
        yield row, k, s


def snapshot(day, row, k, side):
    """The final known quote is the open of k+15. No high/low/close of that bar."""
    q = day.q
    end = k+15
    price = int(q.op[k])+(int(q.spread[k-1]) if side > 0 else 0)
    quotes = q.op[k+1:end+1]+(q.spread[k:end] if side < 0 else 0)
    pnl = side*(quotes-price)-40
    vol = before(day, row)
    return dict(day=day.date, k=k, side=side, start=q.stamps[k], check=q.stamps[end],
                clock=int(day.times[end]), price=price, path=pnl.tolist(),
                now=int(pnl[-1]), best=int(max(pnl)), vol=vol,
                group="gave_back" if max(pnl) > 0 else "never")


def distance(a, b):
    if (a["day"][:4] != b["day"][:4] or a["side"] != b["side"] or a["day"] == b["day"]
            or a["group"] == b["group"] or max(a["now"], b["now"]) >= 0):
        return None
    loss, clock = abs(a["now"]-b["now"]), abs(a["clock"]-b["clock"])
    low, high = sorted((a["vol"], b["vol"]))
    if (loss > LIMITS["loss"] or clock > LIMITS["clock"] or low <= 0
            or high > low*LIMITS["vol_ratio"]):
        return None
    return 4*loss/LIMITS["loss"] + clock/LIMITS["clock"] + (high/low-1)/(LIMITS["vol_ratio"]-1)


def match(rows):
    """Maximum cardinality, then minimum total mismatch, without replacement."""
    from scipy.optimize import linear_sum_assignment

    by_key = defaultdict(list)
    for row in rows:
        by_key[row["day"][:4], row["side"]].append(row)
    matched, candidates = [], set()
    for group in by_key.values():
        a = [r for r in group if r["group"] == "never"]
        b = [r for r in group if r["group"] == "gave_back"]
        if not a or not b:
            continue
        skip = 7*(len(a)+1)
        cost = np.full((len(a), len(b)+len(a)), float(skip))
        cost[:, :len(b)] = skip*2
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                value = distance(x, y)
                if value is not None:
                    candidates.update((x["start"], y["start"]))
                    cost[i, j] = value
        ii, jj = linear_sum_assignment(cost)
        for i, j in zip(ii, jj, strict=True):
            if j < len(b):
                matched.append(dict(never=a[i]["start"], gave_back=b[j]["start"],
                                    distance=float(cost[i, j])))
    return sorted(matched, key=lambda p: (p["distance"], p["never"], p["gave_back"])), candidates


def run():
    frozen = read("quote_twins_recent_frozen")
    if tuple(frozen["period"]) != PERIOD:
        return None
    days = sessions()
    counts, groups, available = Counter(), Counter(), {}
    for row, k, side in eligible(frozen["pairs"], days):
        day = days[row["day"]]
        r = snapshot(prefix(day, k+16), row, k, side)
        counts["total"] += 1
        if r["now"] >= 0:
            counts["flat" if r["now"] == 0 else "positive"] += 1
            continue
        groups[r["group"]] += 1
        if not r["vol"]:
            counts["missing_history"] += 1
            continue
        available[r["start"]] = r
    pairs, candidates = match(available.values())
    counts.update(pairs=len(pairs), no_partner=len(available)-len(candidates),
                  not_selected=len(candidates)-2*len(pairs))
    samples = {}
    for p in pairs:
        samples.setdefault(p["never"][:4], p)
    print(counts, groups, samples)
    return write(FROZEN, dict(period=PERIOD, limits=LIMITS, counts=counts, groups=groups,
                              available=available, examples=samples, pairs=pairs))


if __name__ == "__main__":
    print(run())
