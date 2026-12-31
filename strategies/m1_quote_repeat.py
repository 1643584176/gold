"""Freeze two complete same-side excursions from a previously observed Bid close."""
from collections import Counter, defaultdict

import numpy as np

from .m1_fixed_clock import write
from .m1_market import prefix
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_two_directions import step


FROZEN = "quote_repeat_recent_frozen"
LIMITS = dict(clock=120, depth=1.25, vol=1.25)


def anchors(day, start, stop):
    """Use the first Bid and each full price step from the latest anchor."""
    bids = day.q.close
    ref, width = start, step(day, start)
    seen = {int(bids[start])}
    yield start
    for j in range(start+1, stop):
        if abs(int(bids[j])-int(bids[ref])) >= width:
            ref, width = j, step(day, j)
            value = int(bids[j])
            if value not in seen:
                seen.add(value)
                yield j


def waves(values, unit):
    """Positive signed distance is away from the anchor. Ignore sub-unit visits."""
    start, legs = 0, []
    while len(legs) < 2:
        hit = np.flatnonzero(values[start:] >= unit)
        if not hit.size:
            break
        first = start+int(hit[0])
        back = np.flatnonzero(values[first+1:] <= 0)
        if not back.size:
            return legs, int(values[first:].max())
        end = first+1+int(back[0])
        peak = first+int(values[first:end].argmax())
        legs.append((first, peak, end))
        start = end+1
    return legs, None


def event(day, anchor, sign, stop, counts):
    q = day.q
    unit = step(day, anchor)
    level = int(q.close[anchor])
    values = sign*(q.close[anchor:stop]-level)
    legs, pending = waves(values, unit)
    if not legs:
        counts["no_first" if pending is None else "unfinished_first"] += 1
        return None
    f1, p1, b1 = legs[0]
    old = int(values[p1])
    if len(legs) == 1:
        if pending is None:
            counts["no_second"] += 1
        else:
            counts["broken_open" if pending > old else "unfinished_second"] += 1
        return None
    f2, p2, b2 = legs[1]
    j = anchor+b2
    depth = int(values[p2])
    excess = np.flatnonzero(values[f2:b2] > old)
    n = len(excess)
    kind = ("short" if depth < old else "equal" if depth == old else
            "single" if n == 1 else "multiple")
    counts[kind] += 1
    if j+1 >= day.cutoff or day.times[j+1] != day.times[j]+1:
        counts["no_next"] += 1
        return None
    beyond = anchor+f2+int(excess[0]) if n else None
    inside = None
    if n:
        inside = beyond+1+int(np.flatnonzero(values[beyond-anchor+1:b2+1] <= old)[0])
    vol = None
    if j >= 60 and day.times[j]-day.times[j-60] == 60:
        vol = float(np.median(q.high[j-60:j]-q.low[j-60:j]))
    bid = int(q.close[j])
    return dict(day=day.date, stamp=q.stamps[j], j=j, side=-sign, anchor=anchor, level=level,
                first=anchor+f1, peak1=anchor+p1, back1=anchor+b1, second=anchor+f2,
                peak2=anchor+p2, old=old, depth=depth, unit=unit, outside=n,
                beyond=beyond, inside=inside, kind=kind, bid=bid, ask=bid+int(q.spread[j]),
                minute=int(day.times[j]), vol=vol)


def separate(day, rows):
    """Accept a return only if the previous two-unit comparison has already ended."""
    q = day.q
    active = None
    for r in sorted(rows, key=lambda a: (a["j"], a["anchor"])):
        j = r["j"]
        if active is not None:
            k, width = active
            if j <= k:
                continue
            if day.times[j]-day.times[k] == j-k:
                center = 2*int(q.op[k])+int(q.spread[k-1])
                movement = 2*q.close[k:j]+q.spread[k:j]-center
                if not np.any(abs(movement) >= 4*width):
                    continue
        active = j+1, r["unit"]
        yield r


def extract(day, counts):
    stop = min(len(day.q.close), day.cutoff)
    cuts = (np.flatnonzero(np.diff(day.times[:stop]) != 1)+1).tolist()
    rows = []
    for i, j in zip([0]+cuts, cuts+[stop], strict=True):
        if i >= j:
            continue
        for anchor in anchors(day, i, j):
            for sign in (1, -1):
                row = event(day, anchor, sign, j, counts)
                if row is not None:
                    rows.append(row)
    return list(separate(day, rows))


def comparison_cost(a, b, strict=False):
    if (a["day"] == b["day"] or a["day"][:4] != b["day"][:4] or a["side"] != b["side"]
            or not a["vol"] or not b["vol"]):
        return None
    gap = abs(a["minute"]-b["minute"])
    if gap > LIMITS["clock"]:
        return None
    score = gap/LIMITS["clock"]
    for key in (("depth", "vol", "old", "unit") if strict else ("depth", "vol")):
        ratio = max(a[key], b[key])/min(a[key], b[key])
        limit = LIMITS.get(key, LIMITS["depth"])
        if ratio > limit:
            return None
        score += (ratio-1)/(limit-1)
    return score


def match(rows, kinds, strict=False):
    """Maximum one-to-one coverage, then least total standardized difference."""
    from scipy.optimize import linear_sum_assignment

    groups = defaultdict(list)
    for r in rows:
        if r["vol"] and (r["kind"] in kinds or r["kind"] == "short"):
            groups[r["day"][:4], r["side"]].append(r)
    pairs = []
    for v in groups.values():
        left = [r for r in v if r["kind"] in kinds]
        right = [r for r in v if r["kind"] == "short"]
        if not left or not right:
            continue
        penalty = 6*(len(left)+1)
        costs = np.full((len(left), len(right)+len(left)), float(penalty))
        costs[:, :len(right)] *= 2
        for i, a in enumerate(left):
            for j, b in enumerate(right):
                cost = comparison_cost(a, b, strict)
                if cost is not None:
                    costs[i, j] = cost
        ii, jj = linear_sum_assignment(costs)
        for i, j in zip(ii, jj, strict=True):
            if j < len(right):
                pairs.append(dict(beyond=left[i]["stamp"], short=right[j]["stamp"],
                                  cost=float(costs[i, j])))
    return sorted(pairs, key=lambda p: (p["cost"], p["beyond"], p["short"]))


def run():
    counts, rows, first = Counter(), {}, []
    for day in sessions().values():
        selected = extract(day, counts)
        if selected:
            first.append(selected[0]["stamp"])
        for r in selected:
            view = prefix(day, r["j"]+1)
            if event(view, r["anchor"], -r["side"], len(view.q.close), Counter()) != r:
                return None
            rows[r["stamp"]] = r
    pairs = {key: match(rows.values(), kinds) for key, kinds in
             (("all", ("single", "multiple")), ("single", ("single",)), ("multiple", ("multiple",)))}
    pairs["daily"] = match([rows[k] for k in first], ("single", "multiple"))
    pairs["strict"] = match(rows.values(), ("single", "multiple"), strict=True)
    examples = {}
    for p in pairs["all"]:
        examples.setdefault(p["beyond"][:4], p)
    print(counts, Counter(r["kind"] for r in rows.values()), len(first),
          {k: len(v) for k, v in pairs.items()}, examples)
    return write(FROZEN, dict(period=PERIOD, counts=counts, limits=LIMITS, rows=rows,
                              first=first, pairs=pairs, examples=examples))


if __name__ == "__main__":
    print(run())
