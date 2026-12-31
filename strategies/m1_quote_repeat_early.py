"""Check earlier observations without requiring the second excursion to return."""
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_quote_repeat import anchors, separate
from .m1_quote_repeat_review import observe, side_stats
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_two_directions import step


FROZEN = "quote_repeat_early_recent_frozen"


def stages(day, a, sign, stop):
    """Strict first break of the old extreme, then its first reclaim, if observed."""
    q = day.q
    level = int(q.close[a])
    unit = step(day, a)
    v = sign*(q.close[a:stop]-level)
    hits = np.flatnonzero(v >= unit)
    if not hits.size:
        return
    first = int(hits[0])
    exits = np.flatnonzero(v[first+1:] <= 0)
    if not exits.size:
        return
    back = first+1+int(exits[0])
    old = int(v[first:back].max())
    new = np.flatnonzero(v[back+1:] >= unit)
    if not new.size:
        return
    second = back+1+int(new[0])
    tests = np.flatnonzero((v[second:] > old) | (v[second:] <= 0))
    if not tests.size:
        return
    b = second+int(tests[0])
    if v[b] <= 0:
        return

    def record(stage, ix):
        j = a+ix
        bid = int(q.close[j])
        return dict(day=day.date, stamp=q.stamps[j], j=j, side=-sign, anchor=a,
                    unit=unit, price=level+sign*old, level=level, bid=bid,
                    ask=bid+int(q.spread[j]), stage=stage, bars=ix-b)

    yield record("break", b)
    touch = np.flatnonzero(v[b+1:] <= old)
    if touch.size:
        yield record("inside", b+1+int(touch[0]))


def freeze():
    counts, selected = Counter(), defaultdict(list)
    for day in sessions().values():
        stop = day.cutoff
        cuts = (np.flatnonzero(np.diff(day.times[:stop]) != 1)+1).tolist()
        signals = defaultdict(list)
        for start, end in zip([0]+cuts, cuts+[stop], strict=True):
            for a in anchors(day, start, end):
                for sign in (1, -1):
                    for r in stages(day, a, sign, end):
                        stage, j = r["stage"], r["j"]
                        counts[stage] += 1
                        if j+1 >= end:
                            counts[stage+"_no_next"] += 1
                        else:
                            signals[stage].append(r)
        for stage, events in signals.items():
            for r in separate(day, events):
                truncated = prefix(day, r["j"]+1)
                view = list(stages(truncated, r["anchor"], -r["side"], r["j"]+1))
                if not view or view[-1] != r:
                    return None
                selected[stage].append(r)
    print(counts, {k:len(v) for k, v in selected.items()})
    return write(FROZEN, dict(period=PERIOD, counts=counts, selected=selected))


def sensitivity(rows):
    """Express marked moves toward the earlier break. Days ranked only for diagnostics."""
    totals = Counter()
    for r in rows:
        totals[r["stamp"][:10]] -= r["marked2"]
    index = set(sorted(totals, key=totals.get, reverse=True)[:5])
    kept = [r for r in rows if r["stamp"][:10] not in index]
    moves = {}
    for label, side in (("upper", -1), ("lower", 1)):
        part = [r for r in rows if r["side"] == side]
        moves[label] = dict(n=len(part), mean=mean(-r["marked2"] for r in part)/2 if part else None)
    moves.update(dates=len(totals), omitted=sorted(index), remaining=len(kept),
                 without_five=mean(-r["marked2"] for r in kept)/2 if kept else None)
    return moves


def review():
    frozen = read(FROZEN)
    if tuple(frozen["period"]) != PERIOD:
        return None
    days = sessions()
    results, paths = {}, {}
    for stage, rows in frozen["selected"].items():
        for distance in (1, 2):
            key = stage+str(distance)
            outcomes = []
            for r in rows:
                hit = observe(days[r["day"]], r, distance*r["unit"])
                if hit is None:
                    return None
                outcomes.append(dict(hit, bars=r["bars"]))
            paths[key] = outcomes
            for year in ("", "2025", "2026"):
                v = [h for h in outcomes if h["stamp"].startswith(year)]
                groups = dict(all=v)
                if stage == "inside":
                    groups.update(one=[h for h in v if h["bars"] == 1],
                                  longer=[h for h in v if h["bars"] > 1])
                results[key+"_"+(year or "both")] = {g: side_stats(items) for g, items in groups.items()}
                if year and stage == "inside":
                    for half in (1, 2):
                        part = [h for h in groups["one"] if (int(h["stamp"][5:7])-1)//6+1 == half]
                        results[f"{key}_{year}H{half}"] = dict(one=side_stats(part), sensitivity=sensitivity(part))
    return write("quote_repeat_early_review_recent", dict(period=PERIOD, stats=results, paths=paths))


if __name__ == "__main__":
    frozen_path = freeze()
    if frozen_path:
        print(frozen_path, review())
