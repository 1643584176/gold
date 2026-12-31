"""Freeze the first return to an underwater mark. Cents/oz. No future outcomes."""
from collections import Counter, defaultdict

import numpy as np

from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_quote_loss_pairs import FROZEN, eligible, snapshot
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


OUTPUT = "quote_return_recent_frozen"
LIMITS = dict(loss=20, elapsed=5, vol_ratio=1.25)
GROUPS = ("reclaimed", "faded")


def boundary(value, start):
    if value >= 0:
        return "covered"
    if value <= 2*start:
        return "double"
    return None


def quote(q, row, i, opening):
    s = row["side"]
    mark = int(q.op[i] if opening else q.close[i])
    if s < 0:
        mark += int(q.spread[i-1 if opening else i])
    return s*(mark-row["price"])-40


def trace(day, row, minutes=45):
    """Stop reading on the first competing outer close or the return's next open."""
    q = day.q
    start, i = row["now"], row["k"]+15
    state = dict(start=row["start"], day=day.date, k=row["k"], now=start,
                 side=row["side"], vol=row["vol"], price=row["price"], group=None)
    for elapsed in range(1, minutes+1):
        j = i+elapsed-1
        if j+1 > day.cutoff or j+1 >= len(q.op) or day.times[j+1]-day.times[i] != elapsed:
            return dict(state, status="incomplete")
        value = quote(q, row, j, False)
        outer = boundary(value, start)
        if state["group"] is None:
            if outer is not None:
                return dict(state, status="direct_"+outer, elapsed=elapsed)
            if 2*value <= 3*start or 2*value >= start:
                state.update(group="reclaimed" if value < start else "faded",
                             first=elapsed, first_value=value)
            continue
        crossing = value >= start if state["group"] == "reclaimed" else value <= start
        if not crossing:
            if outer is None:
                continue
            return dict(state, status="before_"+outer, elapsed=elapsed)
        state.update(elapsed=elapsed, touch=value, stamp=q.stamps[j])
        if outer is not None:
            return dict(state, status="overshoot_"+outer)
        current = quote(q, row, j+1, True)
        state.update(mark=current, at=q.stamps[j+1])
        gap = boundary(current, start)
        if gap is not None:
            return dict(state, status="gap_"+gap)
        return dict(state, status="returned" if elapsed < minutes else "late")
    return dict(state, status="no_return" if state["group"] else "no_half")


def distance(a, b):
    if (a["side"] != b["side"] or a["day"] == b["day"] or a["day"][:4] != b["day"][:4]
            or a["group"] == b["group"] or not a["vol"] or not b["vol"]):
        return None
    x = abs(a["mark"]-b["mark"])
    t = abs(a["elapsed"]-b["elapsed"])
    v = max(a["vol"], b["vol"])/min(a["vol"], b["vol"])
    if x > LIMITS["loss"] or t > LIMITS["elapsed"] or v > LIMITS["vol_ratio"]:
        return None
    return 4*x/LIMITS["loss"]+t/LIMITS["elapsed"]+(v-1)/(LIMITS["vol_ratio"]-1)


def match(rows):
    from scipy.optimize import linear_sum_assignment

    by_key = defaultdict(list)
    for row in rows:
        if row["status"] == "returned" and row["vol"]:
            by_key[row["day"][:4], row["side"]].append(row)
    pairs, possible = [], set()
    for group in by_key.values():
        a, b = ([r for r in group if r["group"] == label] for label in GROUPS)
        if not a or not b:
            continue
        skip = 7*(len(a)+1)
        cost = np.full((len(a), len(b)+len(a)), float(skip))
        cost[:, :len(b)] *= 2
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                score = distance(x, y)
                if score is not None:
                    possible.update((x["start"], y["start"]))
                    cost[i, j] = score
        ii, jj = linear_sum_assignment(cost)
        for i, j in zip(ii, jj, strict=True):
            if j < len(b):
                pairs.append(dict(reclaimed=a[i]["start"], faded=b[j]["start"],
                                  score=float(cost[i, j])))
    return sorted(pairs, key=lambda p: (p["score"], p["reclaimed"], p["faded"])), possible


def run():
    source = read("quote_twins_recent_frozen")
    prior = read(FROZEN)
    if any(tuple(d["period"]) != PERIOD for d in (source, prior)):
        return None
    days, rows = sessions(), {}
    for origin, k, s in eligible(source["pairs"], days):
        day = days[origin["day"]]
        base = snapshot(prefix(day, k+16), origin, k, s)
        if base["now"] >= 0:
            continue
        if base["vol"] and prior["available"].get(base["start"]) != base:
            return None
        event = trace(day, base)
        if "elapsed" in event:
            view = prefix(day, k+16+event["elapsed"])
            if trace(view, base) != event:
                return None
        rows[base["start"]] = event
    if len(rows) != sum(prior["groups"].values()):
        return None
    pairs, possible = match(rows.values())
    samples = {}
    for p in pairs:
        samples.setdefault(p["reclaimed"][:4], p)
    counts = Counter(r["status"] for r in rows.values())
    usable = sum(r["status"] == "returned" and bool(r["vol"]) for r in rows.values())
    matching = dict(usable=usable, missing_history=counts["returned"]-usable,
                    no_partner=usable-len(possible), not_selected=len(possible)-2*len(pairs),
                    paired=len(pairs))
    print(counts, matching, samples)
    return write(OUTPUT, dict(period=PERIOD, limits=LIMITS, counts=counts, matching=matching,
                              rows=rows, pairs=pairs, examples=samples))


if __name__ == "__main__":
    print(run())
