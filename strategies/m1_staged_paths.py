"""Matched paths around a two-day cost estimate. Never generate a trade or infer ownership."""
from collections import Counter, defaultdict
from itertools import combinations
from statistics import median

import numpy as np

from .m1_cost_turns import turns
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day, prefix
from .m1_staged_basis import value


def category(row):
    touch = row["contacts"].get("combined")
    if row["day2"] != "intact":
        return row["day2"]
    if row["start2"] <= 0:
        return "under_at_open"
    if touch is None:
        return "censored"
    # Active only while both source days are among the preceding five quote days.
    if touch["age"] > 4:
        return "older"
    return touch["mode"]


def prices(row, spread):
    """Express all references as Bid levels in half cents at a single observed spread."""
    s = row["side"]
    fee = 40+(2*spread if s < 0 else 0)
    return {name: s*(px+(fee if name in ("first", "combined", "second") else 0))
            for name, px in row["refs"].items()}


def freeze(rows):
    """Match the closest two individual break-even levels, using no later observations."""
    pool = defaultdict(list)
    for i, r in enumerate(rows):
        if category(r) != "continuous":
            continue
        t = r["contacts"]["combined"]
        levels = prices(r, t["spread"])
        pool[r["side"], t["position"]].append(
            (i, t["date"], levels["first"], levels["second"], t["bid"]))
    result = []
    for (side, pos), visits in sorted(pool.items()):
        pairs = [(abs(a[2]-b[2])+abs(a[3]-b[3]), abs(a[4]-b[4]), a[0], b[0])
                 for a, b in combinations(visits, 2) if a[1] != b[1]]
        if pairs:
            dist, diff, first, second = min(pairs)
            result.append(dict(side=side, position=pos, distance2=dist,
                               close_difference=diff, ids=[first, second]))
    return result


def first(mask):
    return int(np.argmax(mask)) if mask.any() else None


def reaction(bid, spread, side):
    """Finish the first bounce only at the first confirmed reversal after it starts."""
    start = None
    for i, direction in turns(bid.tolist(), spread.tolist()):
        if direction == side:
            start = i
        elif start is not None:
            lo = int(np.argmin(side*bid[:start+1]))
            hi = start+int(np.argmax(side*bid[start:i+1]))
            return dict(low=lo, up=start, high=hi, confirmed=i)
    return None


def inspect(day, row):
    t, s, refs = row["contacts"]["combined"], row["side"], row["refs"]
    k = t["bar"]
    q = day.q
    if q.stamps[k] != t["stamp"] or q.close[k] != t["bid"] or q.spread[k] != t["spread"]:
        return None
    # Stop observing at the last continuous minute, even if the market reopens later.
    stop = min(len(q.close), day.cutoff)
    gap = first(np.diff(day.times[k:stop]) != 1)
    end = stop if gap is None else k+gap+1
    c, sp = q.close[k:end], q.spread[k:end]
    marks = 2*value(c, sp, s)
    if not len(c) or marks[0]-refs["combined"] != t["margin2"]:
        return None
    hit = first((marks <= refs["first"]) | (marks >= refs["second"]))
    if hit is None:
        outcome, j = ("gap" if gap is not None else "cutoff"), len(c)-1
    else:
        outcome, j = ("second" if marks[hit] >= refs["second"] else "first"), hit
    bounce = reaction(c[:j+1], sp[:j+1], s)
    features = None
    if bounce is not None and bounce["confirmed"] < j:
        z = bounce["confirmed"]
        view = prefix(day, k+z+1)
        if reaction(view.q.close[k:], view.q.spread[k:], s) != bounce:
            return None
        features = {}
        for name, px in refs.items():
            path = marks if name in ("first", "combined", "second") else 2*s*c
            features[name] = ("above" if path[z] > px else
                              "lost" if path[:z+1].max() > px else "below")
    offsets = {}
    for name, px in refs.items():
        a = row["contacts"].get(name)
        offsets[name] = ("earlier" if a and a["stamp"] < t["stamp"] else
                         "same" if a and a["stamp"] == t["stamp"] else
                         "later" if a and a["stamp"] <= q.stamps[k+j] else "not_yet")
    return dict(date=day.date, stamp=t["stamp"], position=t["position"], side=s, age=t["age"],
                levels2=prices(row, t["spread"]), status=outcome, terminal=q.stamps[k+j],
                gap_after=q.stamps[end-1] if gap is not None else None, offset=offsets,
                bounce=bounce, features=features, close=c[:j+1].tolist(),
                spread=sp[:j+1].tolist())


def describe(rows):
    cases = list(rows.values())
    out = dict(outcomes=Counter(r["status"] for r in cases), by_position={}, by_level={})
    for position in ("flat", "aligned", "opposed"):
        out["by_position"][position] = Counter(
            r["status"] for r in cases if r["position"] == position)
    for name in ("first", "second", "open_mid", "range_mid", "old_first", "old_second"):
        dist = [abs(r["levels2"][name]-r["levels2"]["combined"]) for r in cases]
        out["by_level"][name] = dict(median2=median(dist) if dist else None,
                                     exact=dist.count(0),
                                     offset=Counter(r["offset"][name] for r in cases))
    out["reaction"] = Counter((r["features"]["combined"] if r["features"] else "unconfirmed")
                              +"/"+r["status"] for r in cases)
    out["raw_mid"] = Counter(r["offset"]["open_mid"]+"/"+r["status"] for r in cases)
    out["at_reversal"] = {}
    for name in ("open_mid", "range_mid", "old_first", "old_second"):
        groups = defaultdict(Counter)
        for r in cases:
            state = r["features"]
            if state:
                a, b = state["combined"] == "above", state[name] == "above"
                key = "both" if a and b else "cost_only" if a else "other_only" if b else "neither"
                groups[key][r["status"]] += 1
        out["at_reversal"][name] = groups
    return out


def shared_close(pair, cases, index):
    """Retrospective illustration only. Keep separate from the first-contact comparison."""
    visits, days = [], []
    for ident in pair["ids"]:
        obs = cases[ident]
        day = get_day(obs["date"], index)
        q, s = day.q, obs["side"]
        k = q.stamps.index(obs["stamp"])
        # Translate the first cost back to signed proceeds so short spreads can vary.
        px = s*obs["levels2"]["first"]-40-(2*int(q.spread[k]) if s < 0 else 0)
        mark = 2*value(q.close[k:day.cutoff], q.spread[k:day.cutoff], s)
        j = first(mark <= px)
        if j is None:
            return None
        found = defaultdict(list)
        for i in range(k+j, day.cutoff):
            if i and day.times[i]-day.times[i-1] == 1 and s*(q.close[i]-q.close[i-1]) < 0:
                found[int(q.close[i])].append(i)
        visits.append(found)
        days.append((day, k+j, k))
    common = set(visits[0]) & set(visits[1])
    if not common:
        return None
    def rank(price):
        a, b = (v[price][0]-start for v, (_, start, _) in zip(visits, days))
        return max(a, b), a+b, price
    same = min(common, key=rank)
    paths = []
    for ident, v, (day, start, k) in zip(pair["ids"], visits, days, strict=True):
        q = day.q
        ref = cases[ident]
        gaps = np.flatnonzero(np.diff(day.times[k:day.cutoff]) != 1)+k+1
        for i in v[same]:
            begin = int(gaps[gaps <= i].max(initial=k))
            end = int(gaps[gaps > i].min(initial=day.cutoff))
            close = q.close[i:end]
            first_cost = ref["levels2"]["first"]
            distance = abs(first_cost-2*same)
            offset = first(2*np.abs(close-same) >= distance)
            paths.append(dict(stamp=q.stamps[i], first_touch=q.stamps[start],
                              begin=q.stamps[begin], end=q.stamps[end-1],
                              first_cost2=first_cost, equal_distance=offset,
                              bounce=reaction(close, q.spread[i:end], ref["side"]),
                              before=q.close[begin:i+1].tolist(), after=q.close[i+1:end].tolist()))
    return dict(bid=same, visits=paths)


def run():
    idx = read("quote_index")
    if idx["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for period in ("early", "main"):
        rows = read(f"staged_{period}_basis")["rows"]
        pairs = freeze(rows)
        cases = {}
        for i, row in enumerate(rows):
            if category(row) != "continuous":
                continue
            day = get_day(row["contacts"]["combined"]["date"], idx["days"])
            obs = inspect(day, row)
            if obs is None:
                return None
            cases[i] = obs
        summary = describe(cases)
        summary["source"] = Counter(category(r) for r in rows)
        selected = next((p for p in pairs if p["side"] == 1 and p["position"] == "opposed"), None)
        example = shared_close(selected, cases, idx["days"]) if selected else None
        print(period, summary["source"], summary["outcomes"], flush=True)
        write(f"staged_{period}_paths", dict(summary=summary, pairs=pairs, cases=cases,
                                            illustration=example))
    return True


if __name__ == "__main__":
    print(run())
