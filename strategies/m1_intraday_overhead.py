"""Check prior higher closes at matching near-band expansions. No quote after the signal is used."""
from itertools import combinations

import numpy as np

from .m1_fixed_clock import read, write
from .m1_intraday_density import zone
from .m1_intraday_profile import run
from .m1_market import prefix


LABEL = "intraday_overhead"
MODES = ("base", "all_day", "fringe", "fresh", "revisit", "tolerance")


def overhead(day, j):
    row = zone(day, j)
    if row["kind"] != "fringe":
        return None
    p = day.q.close
    higher = np.flatnonzero(p[:j] > p[j])
    gaps = int(day.times[j]-day.times[0]-j)
    kind = "gap" if gaps else "revisit" if higher.size else "fresh"
    return dict(kind=kind, close=int(p[j]), previous=int(p[j-1]), upper=row["hi"],
                clearance=int(p[:j].max())-int(p[j]),
                missing=gaps, higher=len(higher), signal=day.q.stamps[j])


def context(day, events):
    keys = [k for k, tag, s in events if tag == "expand" and s == 1]
    entries = dict(all_day=keys, fringe=[], fresh=[], revisit=[], tolerance=[])
    rows = {}
    for k in keys:
        r = overhead(day, k-1)
        if r != overhead(prefix(day, k), k-1):
            return None
        if r is not None:
            rows[day.q.stamps[k]] = r
            entries["fringe"].append(k)
            if r["kind"] != "gap":
                entries[r["kind"]].append(k)
                # Sensitivity to treating differences of at most one dollar as equal.
                if r["clearance"] > 100:
                    entries["tolerance"].append(k)
    return entries, rows


def price_pair(events, logs):
    """Choose closest signal closes on different days. Reveal fills only after matching."""
    entries = {s: v["events"][s] for v in events.values() for s in v["plans"]["fringe"]["added"]}
    indices = sorted(t["entry"] for t in logs if t["ounces"] == 20 and t["entry"] in entries)
    pairs = ((abs(entries[x]["close"]-entries[y]["close"]), x, y)
             for x, y in combinations(indices, 2) if x[:10] != y[:10])
    best = min(pairs, default=None)
    if best is None:
        return None
    selected = {t["entry"]: t for t in logs if t["entry"] in best[1:]}
    return [dict(entries[k], trade=selected[k]) for k in best[1:]]


def study():
    if not run(LABEL, MODES, context):
        return None
    name = LABEL+"_recent_0_"
    old = "intraday_density_recent_0_"
    books, logs = read(name+"books"), read(name+"trades")
    before = read(old+"books")
    if (logs["fringe"] != read(old+"trades")["fringe"] or
            read(name+"windows")["fringe"] != read(old+"windows")["fringe"] or
            any(v != before[k] for k, v in books.items() if k.startswith("fringe-"))):
        return None
    pair = price_pair(read(name+"events"), logs["fringe"])
    if pair:
        write(name+"pair", pair)
        omitted = {r["signal"][:10] for r in pair}
        review = {}
        for m in MODES[1:]:
            delta = {d: v-books["base-0-0"][-1][d] for d, v in books[m+"-0-0"][-1].items()}
            other = sorted(v for d, v in delta.items() if d not in omitted)
            review[m] = dict(by_year={y: sum(v for d, v in delta.items() if d.startswith(y))
                                      for y in sorted({d[:4] for d in delta})},
                             excluding_pair=sum(other), excluding_pair_and_five=sum(other[:-5]),
                             improved=sum(v > 0 for v in delta.values()),
                             worse=sum(v < 0 for v in delta.values()))
        return write(name+"review", review)
    return None


if __name__ == "__main__":
    print(study())
