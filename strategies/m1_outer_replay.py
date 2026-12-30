"""Second breach before a middle-band return. Add each branch to the frozen book."""
from collections import Counter
from multiprocessing import Pool

import numpy as np

from .m1_accounts import limited
from .m1_bollinger import N, bands, fixed
from .m1_bollinger_replay import replay
from .m1_clock_replay import PERIODS
from .m1_execution import cut
from .m1_fixed_clock import read, write
from .m1_outer_edge import branch, observe
from .m1_revisit_replay import merge
from .m1_revisit_review import conflicts


MODES = ("base", "drive", "bounce", "both")
STOP = 500


def plans(day, base, distance):
    rows = observe(day)
    if rows is None:
        return None
    def signals():
        for r in rows:
            which = branch(r)
            if which:
                yield r, which, r["side"] if which == "bounce" else -r["side"]

    return assemble(day, base, distance, MODES, signals())


def assemble(day, base, distance, modes, signals):
    """Same-side recross at the close, execution on the next continuous open."""
    c, end = day.q.close, day.cutoff
    sums = bands(c[:end])[0]
    delta = N*c[:end]-sums
    hits = {s: np.flatnonzero(s*delta >= 0) for s in (1, -1)}
    orders = {m: [] for m in modes[1:]}
    info, stats = {}, Counter()
    for r, which, direction in signals:
        if not which:
            continue
        stats[which] += 1
        i, s = r["second"]["i"], r["side"]
        k = i+1
        if k >= end or day.times[k] != day.times[i]+1:
            stats["no_open"] += 1
            continue
        tr = fixed(day, k, direction, distance)
        if tr is None:
            stats["invalid"] += 1
            continue
        # Both variants close at the first return to the mean from the breached side.
        pos = int(hits[s].searchsorted(k))
        j = int(hits[s][pos])+1 if pos < len(hits[s]) else end
        if j < end and j <= tr[4]:
            tr = cut(tr, j)
            reason = "stop" if direction*(int(tr[6][j])-tr[3]) <= 0 else "middle"
        else:
            reason = "stop" if tr[4] < end else "close"
        stamp = day.q.stamps[k]
        if stamp in info or tr[3] != tr[2]-direction*distance:
            return None
        item = (len(info), tr)
        orders[which].append(item)
        orders["both"].append(item)
        info[stamp] = dict(reason=reason, branch=which, source=r["first"]["stamp"],
                           end=day.q.stamps[tr[4]], signal=int(c[i]), mean20=int(sums[i]),
                           last20=int(sums[j-1]) if reason == "middle" else None)
    paths, tags = dict(base=base), dict(base={})
    for m, additions in orders.items():
        paths[m], tags[m] = merge(day, base, additions)
    return paths, tags, dict.fromkeys(modes, limited(day, base)), info, stats


def review(name, modes=MODES):
    logs, books, stats = (read(f"{name}_{k}") for k in ("trades", "books", "summary"))
    original = {t["entry"]: t for t in logs["base"]}
    result = {}
    for m in modes[1:]:
        rows = logs[m]
        if any(a["exit"] >= b["entry"] for a, b in zip(rows, rows[1:])):
            return None
        remaining = {t["entry"]: t for t in rows if "event" not in t}
        added, by_year = Counter(), Counter()
        for t in rows:
            if "event" not in t:
                continue
            if m not in ("both", t["branch"]) or t["source"] >= t["entry"]:
                return None
            added[t["branch"]] += 1
            added[t["event"]] += 1
            added["net"] += t["pnl"]
        missed = sum(original[k]["pnl"] for k in original.keys()-remaining.keys())
        novel = sum(remaining[k]["pnl"] for k in remaining.keys()-original.keys())
        changed = sum(remaining[k]["pnl"]-original[k]["pnl"] for k in remaining.keys() & original.keys())
        a, b = books[m+"-0-0"][-1], books["base-0-0"][-1]
        diff = {d: a.get(d, 0)-b.get(d, 0) for d in a.keys() | b.keys()}
        for d, v in diff.items():
            by_year[d[:4]] += v
        if (sum(diff.values()) != added["net"]-missed+novel+changed or
                sum(sorted(diff.values())[:-5]) != stats[m+"-0-0"]["ex_top5"]):
            return None
        result[m] = dict(added=added, missed_net=missed, new_original=novel, changed=changed,
                         conflicts=conflicts(logs["base"], rows), years=by_year)
    return write(name+"_review", result)


def run_period(args):
    name = replay((*args, STOP), study="outer", modes=MODES, builder=plans)
    return name if name and review(name) else None


if __name__ == "__main__":
    with Pool(2) as pool:
        print(pool.map(run_period, PERIODS))
