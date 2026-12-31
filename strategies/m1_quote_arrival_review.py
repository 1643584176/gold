"""Open-centred, equal-distance price outcomes after opposite approaches."""
from collections import Counter

import numpy as np

from .m1_fixed_clock import read, write
from .m1_quote_arrivals import FROZEN, TIGHT, comparable, key
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


def race(day, row, multiple=1):
    q = day.q
    k = row["j"]+1
    stop = min(day.cutoff, len(q.op)-1)
    if (k >= stop or q.stamps[k-1] != row["stamp"] or q.close[k-1] != row["bid"]
            or q.close[k-1]+q.spread[k-1] != row["ask"] or day.times[k]-day.times[k-1] != 1):
        return None
    f = int(q.spread[k-1])
    center = 2*int(q.op[k])+f
    result = dict(stamp=row["stamp"], side=row["side"], at=q.stamps[k], center2=center)
    gaps = np.flatnonzero(np.diff(day.times[k:stop+1]) != 1)
    last = k+int(gaps[0]) if gaps.size else stop
    moves = 2*q.close[k:last]+q.spread[k:last]-center
    hits = np.flatnonzero(abs(moves) >= 2*multiple*row["unit"])
    if not hits.size:
        return dict(result, outcome="gap" if gaps.size else "cutoff")
    h = int(hits[0])
    i = k+h
    direction = 1 if moves[h] > 0 else -1
    outcome = "continue" if direction == row["side"] else "reverse"
    check = 2*int(q.op[i+1])+int(q.spread[i])-center
    return dict(result, outcome=outcome, direction=direction, waited=h+1, hit=q.stamps[i],
                bid=int(q.close[i]), move2=int(moves[h]), next_at=q.stamps[i+1], next2=check,
                remains=direction*check >= 2*multiple*row["unit"])


def joint(a, b):
    if "direction" not in a or "direction" not in b:
        return "incomplete"
    if a["direction"] == b["direction"]:
        return "both_up" if a["direction"] == 1 else "both_down"
    return a["outcome"]


def stats(pairs):
    result = dict(n=len(pairs), joint=Counter(p["joint"] for p in pairs))
    for name in ("earlier", "later"):
        events = [p[name] for p in pairs]
        result[name] = dict(counts=Counter(t["outcome"] for t in events),
                            retained=Counter(t["outcome"] for t in events if t.get("remains")),
                            rising=Counter(t["outcome"] for t in events if t["side"] == 1),
                            falling=Counter(t["outcome"] for t in events if t["side"] == -1))
    return result


def run(tight=False):
    suffix = "_tight" if tight else ""
    data = read(FROZEN+suffix)
    if tuple(data["period"]) != PERIOD or data.get("limits") != (TIGHT if tight else None):
        return None
    days, results, details = sessions(), {}, {}
    for multiple in (1, 2):
        pairs = []
        used = set()
        for pair in data["pairs"]:
            a, b = pair["earlier"], pair["later"]
            if (key(a) != key(b, True) or a["day"] >= b["day"]
                    or a["day"] in used or b["day"] in used or a["unit"] != b["unit"]
                    or (tight and not comparable(a, b))):
                return None
            used.update((a["day"], b["day"]))
            x, y = (race(days[r["day"]], r, multiple) for r in (a, b))
            if x is None or y is None:
                return None
            pairs.append(dict(earlier=x, later=y, joint=joint(x, y)))
        results[multiple] = {year or "all": stats([p for p in pairs if p["later"]["stamp"].startswith(year)])
                             for year in ("", "2025", "2026")}
        details[multiple] = pairs
    return write("quote_arrival_review_recent"+suffix, dict(period=PERIOD, results=results, details=details))


if __name__ == "__main__":
    print(run())
    print(run(tight=True))
