"""Anchor-free intervals containing the most completed M1 closes before each signal."""
import numpy as np

from .m1_intraday_profile import KINDS, choices, run
from .m1_market import prefix
from .m1_two_directions import step


LABEL = "intraday_density"
MODES = ("base", "all_day", *KINDS, "migration")


def densest(prices, width):
    """Return every maximising integer left edge, compressed as inclusive ranges."""
    p = np.sort(prices)
    right = np.searchsorted(p, p+width, side="left")
    totals = right-np.arange(len(p))
    count = int(totals.max())
    # A winning set with first and last close a,b fits exactly when b-width < left <= a.
    spans = [(int(p[right[i]-1])-width+1, int(p[i])) for i in np.flatnonzero(totals == count)]
    return count, spans


def zone(day, j):
    prices = day.q.close[:j]
    w = step(day, j)
    count, spans = densest(prices, w)
    left = spans[0][0]
    right = spans[-1][1]
    row = dict(width=w, count=count, spans=spans, lo=left, hi=right+w)
    if count < 2:
        return dict(row, kind="sparse")
    if right >= left+w:
        return dict(row, kind="tie")
    # Membership is invariant within each span. Check every winning set for gaps.
    last = min(int(np.flatnonzero((prices >= a) & (prices < a+w))[-1]) for a, _ in spans)
    prev, now = int(prices[-1]), int(day.q.close[j])
    if day.times[j]-day.times[last] != j-last:
        kind = "gap"
    elif now < left+w:
        kind = "inside_or_below"
    elif now < right+w:
        kind = "ambiguous"
    elif prev < left:
        kind = "jump"
    elif right <= prev < left+w:
        kind = "launch"
    elif right+w <= prev < left+2*w:
        kind = "fringe"
    elif prev >= right+2*w:
        kind = "extended"
    else:
        kind = "ambiguous"
    return dict(row, kind=kind, last=last)


def valid_zone(row):
    return row is not None and row["kind"] not in ("tie", "gap", "sparse")


def inspect(day, events):
    q = day.q
    n = min(len(q.close), day.cutoff-1)
    signals = {k-1: side for k, tag, side in events if tag == "expand" and k <= n}
    rows = {}
    prior = active = None
    for j in range(1, n):
        if day.times[j]-day.times[j-1] != 1 or day.times[j+1]-day.times[j] != 1:
            prior = active = None
            continue
        if j in signals:
            row = zone(day, j)
            active = None
            if signals[j] == 1:
                rows[j+1] = row
                if valid_zone(row) and q.close[j] >= row["hi"]:
                    if valid_zone(prior) and row["lo"] >= prior["hi"]:
                        row["migrated"] = True
                    active = row
            prior = row
        elif active is not None and q.low[j] <= active["hi"]:
            # First touch must test every possible upper edge and close above them all.
            w = active["width"]
            if active["hi"]-w <= q.low[j] <= active["lo"]+w and q.close[j] >= active["hi"]:
                active["retest"] = j+1
            active = None
    return rows


def context(day, events):
    rows = inspect(day, events)
    selected = [k for k, tag, s in events if tag == "expand" and s == 1]
    if list(rows) != selected:
        return None
    entries = dict(all_day=selected, **choices(rows), migration=[k for k, v in rows.items() if v.get("migrated")])
    records = {}
    for k, row in rows.items():
        old = inspect(prefix(day, k), events).get(k)
        if old != {a: b for a, b in row.items() if a != "retest"}:
            return None
        info = row.copy()
        if "retest" in row:
            if inspect(prefix(day, row["retest"]), events).get(k) != row:
                return None
            info["retest"] = day.q.stamps[row["retest"]]
        records[day.q.stamps[k]] = info
    return entries, records


if __name__ == "__main__":
    print(run(LABEL, MODES, context))
