"""Freeze same-Bid, same-Ask paths using only information available at each M1 close."""
from collections import Counter, defaultdict
from copy import copy

import numpy as np

from .m1_fixed_clock import read, write
from .m1_market import get_day, prefix
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_two_directions import Major, direction, step


def history(day, j, side, state):
    """The earlier hour excludes all 16 closes used in shape matching."""
    q = day.q
    old = None
    if j >= 75 and day.times[j]-day.times[j-75] == 75:
        before = q.close[j-75:j-15]
        above = int(np.sum(before > q.close[j]+q.spread[j]))
        below = int(np.sum(before+q.spread[j-75:j-15] < q.close[j]))
        old = side*(int(above > 30)-int(below > 30))
    return dict(day=day.date, j=j, stamp=q.stamps[j], side=side, bid=int(q.close[j]),
                spread=int(q.spread[j]), path=q.close[j-15:j+1].tolist(),
                big=side*direction(state), prior=old, unit=step(day, j))


def origins(day):
    """Both legs clear the round-trip price cost. No restriction on successive returns."""
    q = day.q
    j = np.arange(15, min(day.cutoff-1, len(q.close)))
    d1, d2 = q.close[j-15]-q.close[j-5], q.close[j]-q.close[j-5]
    fee = q.spread[j]+40
    ok = ((day.times[j+1]-day.times[j-15] == 16) & (d1*d2 > 0)
          & (abs(d1) >= fee) & (abs(d2) >= fee))
    return [(int(i), int(np.sign(d))) for i, d in zip(j[ok], d2[ok])]


def match(day, major, pool, counts):
    """Only earlier dates are available to the current path. Do not consult outcomes."""
    today = []
    candidates = []
    for j, side in origins(day):
        key = day.date[:4], int(day.q.close[j]), int(day.q.spread[j]), side
        b = history(day, j, side, major[j])
        counts["origins"] += 1
        for a in pool.get(key, ()):
            counts["same_quote"] += 1
            dist = sum((x-y)**2 for x, y in zip(a["path"], b["path"], strict=True))
            if dist <= len(b["path"])*b["unit"]**2:
                candidates.append((dist, a, b))
        today.append((key, b))
    for key, b in today:
        pool[key].append(b)
    return candidates


def select(pairs, spacing=32):
    """First available match, closest earlier trajectory. Reserve both observation spans."""
    used = defaultdict(set)
    selected = []
    for dist, a, b in sorted(pairs, key=lambda p: (p[2]["stamp"], p[0], p[1]["stamp"])):
        if any(z["j"] in used[z["day"]] for z in (a, b)):
            continue
        for z in (a, b):
            used[z["day"]].update(range(z["j"]-spacing+1, z["j"]+spacing))
        selected.append(dict(distance2=dist, a=a, b=b))
    return selected


def exemplars(pairs):
    """Choose cases by past path distance alone, before looking at either outcome."""
    result = {}
    for r in sorted(pairs, key=lambda p: (p["distance2"], p["b"]["stamp"])):
        a, b = r["a"], r["b"]
        if a["big"]*b["big"] == -1:
            result.setdefault(a["day"][:4], [a["stamp"], b["stamp"]])
    return result


def run():
    idx = read("quote_index")["days"]
    big = Major()
    for d in read("base_recent_scope")["warmup"]:
        big.scan(get_day(d, idx))
    days = sessions()
    before, pool, counts, pairs = {}, defaultdict(list), Counter(), []
    for d, day in days.items():
        before[d] = copy(big)
        pairs.extend(match(day, big.scan(day), pool, counts))
    selected = select(pairs)
    counts["close_path"] = len(pairs)
    counts["selected"] = len(selected)
    for d in {z["day"] for p in selected for z in (p["a"], p["b"])}:
        # Verify the quote session against the original CSV, not just the cached array.
        raw, day = get_day(d, idx), days[d]
        if (day.cutoff != raw.cutoff or not np.array_equal(day.times, raw.times)
                or any(not np.array_equal(x, y) for x, y in zip(raw.q, day.q, strict=True))):
            return None
    for p in selected:
        for z in (p["a"], p["b"]):
            d, j = z["day"], z["j"]
            view = prefix(days[d], j+1)
            state = copy(before[d]).scan(view)[-1]
            seen = origins(view)
            if not seen or seen[-1] != (j, z["side"]) or history(view, j, z["side"], state) != z:
                return None
    examples = exemplars(selected)
    print(counts, examples)
    return write("quote_twins_recent_frozen", dict(period=PERIOD, counts=counts,
                                                    examples=examples, pairs=selected))


if __name__ == "__main__":
    print(run())
