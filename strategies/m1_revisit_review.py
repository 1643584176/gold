"""Compare account-level changes, realized additions and directional diagnostics."""
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np

from .m1_fixed_clock import read, write
from .m1_revisit_replay import COSTS, MODES
from .m1_stop_pair_scores import intervals
from .m1_window_ceiling import disjoint, opportunity


def conflicts(original, modified):
    """Which missing baseline entries actually overlap a new position, exit minute included?"""
    remaining = {t["entry"] for t in modified if "event" not in t}
    occupied = defaultdict(list)
    for t in modified:
        if "event" in t:
            occupied[t["entry"][:10]].append((t["entry"], t["exit"]))
    missing = [t for t in original if t["entry"] not in remaining]
    blocked = [t for t in missing if any(a < t["entry"] <= b
                                       for a, b in occupied[t["entry"][:10]])]
    return dict(missing=len(missing), blocked=len(blocked),
                original_pnl=sum(t["pnl"] for t in blocked))


def group(rows):
    hits = Counter(r["race"] for r in rows)
    n = hits["same"]+hits["opposite"]
    result = dict(n=len(rows), race=hits, share=hits["same"]/n if n else None,
                  hold=sum(r["hold"] for r in rows), guard=sum(r["guard"] for r in rows))
    if n:
        values = np.array([[r["race"] == "same", r["race"] in ("same", "opposite")]
                           for r in rows], dtype=int)
        result["month"] = intervals([r["date"] for r in rows], values, lambda x: x[0]/x[1])
    return result


def compare(mode, stats):
    result = {}
    for c in COSTS:
        pairs = [(stats[f"base-{i}-{c}"], stats[f"{mode}-{i}-{c}"]) for i in range(14)]
        changes = [a["passed"]-b["passed"] for b, a in pairs]
        result[c] = dict(counts=Counter(changes), better=sum(x > 0 for x in changes),
                         same=changes.count(0), worse=sum(x < 0 for x in changes),
                         gains=sum(r["delta"] > 0 for _, r in pairs),
                         trimmed=sum(r["ex_top5"] > 0 for _, r in pairs),
                         fewer_losses=sum(a["losses"] < b["losses"] for b, a in pairs),
                         passes=[r["passed"] for _, r in pairs],
                         min_equity=min(r["minimum"] for _, r in pairs),
                         max_daily=max(r["daily"] for _, r in pairs))
    return result


def review(period, *, study="revisit", modes=MODES):
    def load(name):
        return read(f"{study}_{period}_{name}")
    events, stats, entries, windows = map(load, ("events", "summary", "trades", "windows"))
    ledger = load("books")
    all_rows = [r for v in events.values() for r in v["events"] if "orders" in r]
    first = [next(batch) for _, batch in groupby(all_rows, key=lambda r: r["date"])]
    groups = dict(all=all_rows, first=first)
    for key, subset in (("all", all_rows), ("first", first)):
        for s in sorted({r["status"] for r in all_rows}):
            groups[f"{key}_{s}"] = [r for r in subset if r["status"] == s]
    for label, pick in (("Monday", [0]), ("middle", [1, 2, 3]), ("Friday", [4])):
        groups[label] = [r for r in first if events[r["date"]]["weekday"] in pick]
    for label, pick in (("yesterday", [1]), ("older", [2, 3, 4, 5])):
        groups[label] = [r for r in first if r["age"] in pick]
    report = dict(signals={k: group(v) for k, v in groups.items()}, modes={})
    base = ledger["base-0-0"][-1]
    union = {}
    for m in modes:
        key = m+"-0-0"
        daily = ledger[key][-1]
        additions = [t for t in entries[m] if "event" in t]
        net = sum(t["pnl"] for t in additions)
        labels = Counter()
        for t in additions:
            r = events[t["entry"][:10]]["events"][t["event"]]
            labels[r["status"]] += 1
            labels[r["status"]+"_pnl"] += t["pnl"]
            reason = "early_exit" if "early_exit" in r else "invalidated"
            labels[reason] += int(r[reason] and m != "hold" and t["exit"] == r["orders"][1][1])
        differences = {d: daily.get(d, 0)-base.get(d, 0) for d in events}
        by_year = {}
        for y in sorted({d[:4] for d in events}):
            dates = [d for d in events if d.startswith(y)]
            by_year[y] = dict(delta=sum(differences[d] for d in dates),
                              new=sum(t["pnl"] for t in additions if t["entry"].startswith(y)),
                              net=sum(daily.get(d, 0) for d in dates))
        peaks = sorted(differences, key=differences.get, reverse=True)[:5]
        if (sum(differences.values()) != stats[key]["delta"] or
                sum(v for d, v in differences.items() if d not in peaks) != stats[key]["ex_top5"]):
            return None
        wins = [a for a in windows[m] if a[2] == "target_reached"]
        union[m] = wins
        prev = {x[0] for x in union["base"]}
        curr = {x[0] for x in wins}
        closed = ledger[key][0]
        out = dict(new=len(additions), new_net=net, other_delta=stats[key]["delta"]-net,
                   details=labels, years=by_year, best5=peaks, fills=len(entries[m]),
                   traded_days=len({t["entry"][:10] for t in entries[m]}),
                   windows=opportunity(windows[m])[:3], added=sorted(curr-prev),
                   lost=sorted(prev-curr), passed=[a for a in closed if a[2] == "target_reached"],
                   sensitivity=compare(m, stats))
        if m in ("hold", "guard"):
            out["conflicts"] = conflicts(entries["base"], entries[m])
        report["modes"][m] = out
        print(period, m, out["new"], out["new_net"], out["other_delta"], out["windows"],
              [(v["better"], v["same"], v["worse"], v["gains"], v["trimmed"])
               for v in out["sensitivity"].values()])
    report["joint"] = len(disjoint([a for rows in union.values() for a in rows]))
    return write(f"{study}_{period}_review", report)


if __name__ == "__main__":
    for sample in ("early", "main"):
        print(review(sample))
