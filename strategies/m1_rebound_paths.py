"""Pair completed rebounds before exposing later closes. All distances are in cents."""
from collections import Counter, defaultdict

import numpy as np

from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day


ANCHOR = "2023-03-21T14:45:00+00:00"
DISTANCES = ("previous", "width", "back", "unit")


def distance(a, b):
    return (sum(abs(a[k]-b[k]) for k in DISTANCES), abs(a["close"]-b["close"]))


def freeze(rows):
    """Choose examples with no outcome labels, including the earlier hand-selected case."""
    groups = defaultdict(list)
    for r in rows:
        if r["room"] > 0:
            groups[r["side"], r["position"], r["status"]].append(r)
    matches, anchor = [], next((r for r in rows if r["stamp"] == ANCHOR), None)
    if anchor:
        for status in ("lost", "held", "failed"):
            pool = groups[anchor["side"], anchor["position"], status]
            candidates = ((distance(anchor, b), b["stamp"]) for b in pool if b["date"] != anchor["date"])
            other = min(candidates, default=None)
            if other:
                matches.append(dict(group="anchor", a=ANCHOR, b=other[1], dist=other[0]))
    for side in (1, -1):
        for pos in ("flat", "aligned", "opposed"):
            left, right = groups[side, pos, "lost"], groups[side, pos, "held"]
            candidates = ((distance(a, b), a["stamp"], b["stamp"]) for a in left for b in right
                          if a["date"] != b["date"])
            best = min(candidates, default=None)
            if best:
                matches.append(dict(group="contrast", a=best[1], b=best[2], dist=best[0]))
    return matches


def reveal(day, row):
    """Observe only after confirmation, censoring both comparisons at the same gap."""
    k = row["start"]+row["bar"]
    c = day.q.close
    if day.q.stamps[k] != row["stamp"] or c[k] != row["close"]:
        return None
    z = day.cutoff
    gaps = np.flatnonzero(np.diff(day.times[k:z]) != 1)
    if gaps.size:
        z = k+1+int(gaps[0])
    move = row["side"]*(c[k+1:z]-c[k])
    def hit(mask):
        indices = np.flatnonzero(mask)
        if not indices.size:
            return dict(result="gap" if gaps.size else "cutoff", stamp=day.q.stamps[z-1],
                        price=int(c[z-1]))
        j = int(indices[0])
        return dict(result="high" if move[j] > 0 else "low", stamp=day.q.stamps[k+j+1],
                    price=int(c[k+j+1]))
    if row["room"] < 0:
        edge = dict(result="already", stamp=row["stamp"], price=row["close"])
    else:
        edge = hit((move < -row["room"]) | (move > row["back"]))
    return dict(edge=edge, equal=hit(np.abs(move) >= row["unit"]))


def response(day, row, edge):
    """After a fresh break, compare two equal displacements, then restart from the hit."""
    if row["room"] <= 0 or edge["result"] != "low":
        return None
    q = day.q
    i = q.stamps.index(edge["stamp"])
    s = row["side"]
    depth = s*(row["bottom"]-edge["price"])
    if depth <= 0 or i <= row["start"]+row["bar"]:
        return None
    record = dict(depth=depth, first=None, follow=None)
    start = last = i
    for j in range(i+1, day.cutoff):
        if day.times[j] != day.times[j-1]+1:
            break
        last = j
        delta = int(s*(q.close[j]-q.close[start]))
        if record["first"] is None:
            if abs(delta) < depth:
                continue
            record["first"] = dict(result="back" if delta > 0 else "deeper",
                                   stamp=q.stamps[j], price=int(q.close[j]))
            start = j
        elif abs(delta) >= row["unit"]:
            record["follow"] = dict(result="high" if delta > 0 else "low",
                                    stamp=q.stamps[j], price=int(q.close[j]))
            return record
    key = "first" if record["first"] is None else "follow"
    record[key] = dict(result="cutoff" if last+1 == day.cutoff else "gap",
                       stamp=q.stamps[last], price=int(q.close[last]))
    return record


def summarize(rows, outcomes):
    result = {}
    for status in ("all", "lost", "held", "failed"):
        group = [r for r in rows if status == "all" or r["status"] == status]
        active = [r for r in group if r["room"] > 0]
        def counts(records, test):
            return Counter(outcomes[r["stamp"]][test]["result"] for r in records)
        cross = Counter(outcomes[r["stamp"]]["edge"]["result"]+"/"+
                        outcomes[r["stamp"]]["equal"]["result"] for r in active)
        result[status] = dict(n=len(group), days=len({r["date"] for r in group}),
                              already=sum(r["room"] < 0 for r in group),
                              exact=sum(r["room"] == 0 for r in group),
                              inside=len(active), closer=sum(r["room"] < r["back"] for r in active),
                              edge=counts(active, "edge"), equal=counts(active, "equal"), cross=cross,
                              positions=Counter(r["position"] for r in active))
    return result


def run():
    idx = read("quote_index")
    if idx["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for period in ("early", "main"):
        data = read(f"rebound_{period}_legs")
        rows = [r for day in data.values() for r in day["rows"] if r["kind"] == "larger_lower"]
        pairs = freeze(rows)
        outcomes, responses, day = {}, {}, None
        for r in rows:
            if day is None or day.date != r["date"]:
                day = get_day(r["date"], idx["days"])
            path = reveal(day, r)
            if not path or r["stamp"] in outcomes:
                return None
            outcomes[r["stamp"]] = path
            if r["room"] > 0 and path["edge"]["result"] == "low":
                reaction = response(day, r, path["edge"])
                if not reaction:
                    return None
                responses[r["stamp"]] = reaction
        counts = summarize(rows, outcomes)
        print(period, counts["all"], flush=True)
        write(f"rebound_{period}_paths", dict(pairs=pairs, counts=counts, outcomes=outcomes,
                                              responses=responses))
    return True


if __name__ == "__main__":
    print(run())
