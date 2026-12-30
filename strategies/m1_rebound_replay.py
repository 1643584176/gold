"""Compare an additional entry with changing only the exit of an existing position."""
from collections import Counter

from .m1_clock_replay import PERIODS
from .m1_execution import annotated, cut, order, valid
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day, prefix
from .m1_revisit_exit import exits
from .m1_revisit_replay import build, replay
from .m1_revisit_review import compare, conflicts
from .m1_window_ceiling import disjoint, opportunity


MODES = ("base", "enter", "exit")


def eligible(r):
    """A reclaimed prior low has failed again, but the current trough is still ahead."""
    return r["kind"] == "larger_lower" and r["status"] == "lost" and r["room"] > 0


def invalidation(day, k, end, direction, old):
    """A strict close back through the old level schedules the next opening exit."""
    return next((j+1 for j in range(k, end) if direction*(day.q.close[j]-old) < 0), None)


def event(day, r):
    k, direction = r["start"]+r["bar"]+1, -r["side"]
    if day.q.stamps[k-1] != r["stamp"] or int(day.q.close[k-1]) != r["close"]:
        return None
    if k >= day.cutoff or day.times[k] != day.times[k-1]+1:
        return {}
    out = dict(k=k, direction=direction, old=r["old"], stamp=r["stamp"])
    tr = order(day, k, direction)
    if not valid(tr):
        # An existing position may still be closed on this signal.
        return out
    j = invalidation(day, k, tr[4], direction, r["old"])
    if j is not None and invalidation(prefix(day, j), k, j, direction, r["old"]) != j:
        return None
    final = tr if j is None else cut(tr, j)
    return dict(out, early_exit=j is not None, orders=[list(v) for v in annotated(day, (tr, final))])


def prepare(period, index):
    rows = read(f"rebound_{period}_legs")
    events = {d: {"events": []} for d in rows}
    counts = Counter()
    for d, data in rows.items():
        candidates = [r for r in data["rows"] if eligible(r)]
        if not candidates:
            continue
        day = get_day(d, index)
        for r in candidates:
            result = event(day, r)
            if result is None:
                return None
            counts["confirmed"] += 1
            if result:
                events[d]["events"].append(result)
                counts["continuous"] += 1
                counts["priced"] += int("orders" in result)
    print(period, counts, flush=True)
    return write(f"rebound_{period}_events", events)


def alternatives(day, base, rows, audit):
    result = build(day, base, rows)
    if result is None:
        return None
    plans, tags, primary, _ = result
    closing = exits(day, base, rows, audit)[0]["exit"]
    return (dict(base=base, enter=plans["guard"], exit=closing),
            dict(base={}, enter=tags["guard"], exit={}),
            dict.fromkeys(MODES, primary["base"]), {})


def review(period, audit):
    def load(name):
        return read(f"rebound_{period}_{name}")
    stats, trades, books = map(load, ("summary", "trades", "books"))
    windows, decisions, events = map(load, ("windows", "selection", "events"))
    result = dict(planned=audit, actual=[], modes={})
    for t in trades["exit"]:
        plan = audit.get(t["entry"])
        if not plan or decisions[t["entry"][:10]]["exit"]["regular_only"]:
            continue
        if t["exit"] > plan["exit"] or (t["exit"] == plan["exit"] and t["pnl"] != plan["pnl"]):
            return None
        if t["exit"] == plan["exit"]:
            result["actual"].append(t["entry"])
    extra = [t for t in trades["enter"] if "event" in t]
    changed = 0
    for t in extra:
        row = events[t["entry"][:10]]["events"][t["event"]]
        if row["early_exit"] and t["exit"] == row["orders"][1][1]:
            changed += 1
    result.update(new=len(extra), invalidated=changed, new_net=sum(t["pnl"] for t in extra),
                  conflicts=conflicts(trades["base"], trades["enter"]))
    base = books["base-0-0"][-1]
    wins = []
    for m in MODES:
        daily = books[m+"-0-0"][-1]
        diff = {d: daily.get(d, 0)-base.get(d, 0) for d in events}
        best = sorted(diff.values(), reverse=True)[:5]
        if (sum(diff.values()) != stats[m+"-0-0"]["delta"] or
                sum(diff.values())-sum(best) != stats[m+"-0-0"]["ex_top5"]):
            return None
        years = Counter()
        for d, v in diff.items():
            years[d[:4]] += v
        wins.extend(w for w in windows[m] if w[2] == "target_reached")
        result["modes"][m] = dict(years=years, windows=opportunity(windows[m])[:3],
                                  sensitivity=compare(m, stats), fills=len(trades[m]))
    result["joint"] = len(disjoint(wins))
    print(period, "added", len(extra), "exits", len(result["actual"]), "joint", result["joint"])
    return write(f"rebound_{period}_review", result)


def run():
    idx = read("quote_index")
    if idx["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for period, _, start, end in PERIODS:
        audit = {}
        def builder(day, base, rows):
            return alternatives(day, base, rows, audit)
        if not prepare(period, idx["days"]):
            return None
        if not replay(period, start, end, idx["days"], study="rebound", modes=MODES, builder=builder):
            return None
        if not review(period, audit):
            return None
    return True


if __name__ == "__main__":
    print(run())
