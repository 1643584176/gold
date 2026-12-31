"""Reveal the same open-to-open interval on both sides only after price-only matching."""
from collections import Counter, defaultdict
from statistics import mean, median

from .m1_fixed_clock import read, write
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


def measure(day, row, horizon=15):
    k, s = row["j"]+1, row["side"]
    j = k+horizon
    q = day.q
    if j > day.cutoff or j >= len(q.op):
        return dict(reason="cutoff")
    if day.times[j]-day.times[k-1] != horizon+1:
        return dict(reason="gap")
    a, b = int(q.op[k]), int(q.op[j])
    f, g = int(q.spread[k-1]), int(q.spread[j-1])
    mid2 = s*(2*(b-a)+g-f)
    cost2 = f+g+80
    return dict(reason="ok", move2=mid2, cost2=cost2, same=(mid2-cost2)//2,
                opposite=(-mid2-cost2)//2, start=q.stamps[k], end=q.stamps[j],
                bid=a, ask=a+f, end_bid=b, end_ask=b+g)


def spread_summary(values):
    return dict(n=len(values), mean=mean(values), median=median(values),
                positive=sum(v > 0 for v in values), zero=values.count(0)) if values else dict(n=0)


def compare(pairs, marks, key):
    data = []
    for r in pairs:
        a, b = r["a"], r["b"]
        if {a[key], b[key]} != {-1, 1}:
            continue
        x, y = (a, b) if a[key] == 1 else (b, a)
        data.append((x["day"][:7], y["day"][:7], marks[x["stamp"]]["same"],
                     marks[y["stamp"]]["same"]))
    if not data:
        return dict(n=0)
    months = sorted({m for u, v, _, _ in data for m in (u, v)})
    leave_out = {}
    for m in months:
        changes = [p-q for u, v, p, q in data if m not in (u, v)]
        if changes:
            leave_out[m] = mean(changes)
    return dict(n=len(data), support=spread_summary([p for _, _, p, q in data]),
                against=spread_summary([q for _, _, p, q in data]),
                difference=spread_summary([p-q for _, _, p, q in data]), leave_out=leave_out)


def matched(pairs, marks):
    clean = [p for p in pairs if all(marks[p[k]["stamp"]]["reason"] == "ok" for k in ("a", "b"))]
    counts = Counter()
    for p in clean:
        x, y = [marks[p[k]["stamp"]]["move2"] for k in ("a", "b")]
        counts["same" if x*y > 0 else "different" if x*y < 0 else "tie"] += 1
    return dict(pairs=len(pairs), clean=len(clean), results=counts,
                major=compare(clean, marks, "big"), prior=compare(clean, marks, "prior"))


def conflict_summary(rows, marks):
    groups = defaultdict(list)
    for r in rows:
        outcome = marks[r["stamp"]]
        if outcome["reason"] == "ok":
            groups[r["group"]].append(outcome)
            if r["fresh_loss"]:
                groups["fresh"].append(outcome)
    return {g: {s: spread_summary([t[s] for t in group]) for s in ("same", "opposite")}
            for g, group in groups.items()}


def run():
    frozen = read("quote_twins_recent_frozen")
    other = read("quote_conflicts_recent_frozen")
    if any(tuple(r["period"]) != PERIOD for r in (frozen, other)):
        return None
    days = sessions()
    pairs, conflicts = frozen["pairs"], other["events"]
    marks = {z["stamp"]: measure(days[z["day"]], z) for p in pairs for z in (p["a"], p["b"])}
    opposing = {z["stamp"]: measure(days[z["day"]], z) for z in conflicts}
    if len(marks) != 2*len(pairs) or len(opposing) != len(conflicts):
        return None
    # Keep the first observation when conflict measurement intervals overlap.
    separate, last = [], {}
    for r in conflicts:
        d, j = r["day"], r["j"]
        if j >= last.get(d, -16)+16:
            separate.append(r)
            last[d] = j
    results = {}
    for y in ("2025", "2026", ""):
        group = [r for r in pairs if r["b"]["day"].startswith(y)]
        tight = [r for r in group if r["distance2"] <= 16*(40+r["a"]["spread"])**2]
        results[y or "all"] = dict(paths=matched(group, marks), tight=matched(tight, marks),
            first=conflict_summary([z for z in separate if z["day"].startswith(y)], opposing),
            all_conflicts=conflict_summary([z for z in conflicts if z["day"].startswith(y)], opposing))
    print(results["all"]["paths"]["results"])
    return write("quote_pairs_recent_review", dict(period=PERIOD, marks=marks, opposing=opposing,
        examples=frozen["examples"], separate=[r["stamp"] for r in separate], results=results))


if __name__ == "__main__":
    print(run())
