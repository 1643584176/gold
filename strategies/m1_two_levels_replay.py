"""Account tests after a strict return between L2/L1, first exit and defended pullback."""
from collections import Counter, defaultdict
from multiprocessing import Pool

from .m1_clock_replay import PERIODS
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day
from .m1_rebound_replay import event
from .m1_revisit_replay import build, replay
from .m1_revisit_review import compare, conflicts
from .m1_two_levels import extract
from .m1_window_ceiling import disjoint, opportunity


MODES = ("base", "upper", "lower", "both")


def select(records):
    """At a signal close, opposite calls cancel. Same-side ties use the latest L2 break."""
    groups = defaultdict(list)
    for rec in records:
        p = rec["path"]
        if p["recovery"] == "inside" and p.get("test", {}).get("result") == "extended":
            groups[rec["phases"]["decision"]["stamp"]].append(rec)
    chosen, counts = [], Counter()
    for stamp, group in sorted(groups.items()):
        directions = {r["side"]*(1 if r["path"]["race"] == "upper" else -1) for r in group}
        if len(directions) != 1:
            counts["opposed"] += len(group)
            continue
        counts["duplicates"] += len(group)-1
        r = max(group, key=lambda item: item["phases"]["break"]["stamp"])
        chosen.append((stamp, r, directions.pop()))
    return chosen, counts


def prepare(data, period, index):
    counts, events = Counter(), {}
    for d, records in data.items():
        rows = []
        events[d] = {"events": rows}
        chosen, duplicates = select(records)
        counts.update(duplicates)
        if not chosen:
            continue
        day = get_day(d, index)
        loc = {t: i for i, t in enumerate(day.q.stamps)}
        for stamp, rec, direction in chosen:
            group = rec["path"]["race"]
            counts[group] += 1
            line = rec["old"] if group == "upper" else rec["bottom"]
            close = rec["phases"]["decision"]["price"]
            if direction*(close-line) <= 0:
                return None
            # Reuse the existing strict invalidation exit at the defended level.
            result = event(day, dict(start=0, bar=loc[stamp], side=-direction,
                                     stamp=stamp, old=line, close=close))
            if result is None:
                return None
            if "orders" in result:
                rows.append(dict(result, group=group, source=rec["source"]))
                counts[group+"_priced"] += 1
    write(f"levels_{period}_events", events)
    print(period, counts, flush=True)
    return counts


def alternatives(day, base, rows):
    plans, tags = dict(base=base), dict(base={})
    for m in MODES[1:]:
        # Keep indices stable for the actual fill log across all three variants.
        subset = [r if m == "both" or r["group"] == m else {} for r in rows]
        result = build(day, base, subset)
        if result is None:
            return None
        paths, labels, regular, _ = result
        plans[m], tags[m] = paths["guard"], labels["guard"]
    return plans, tags, dict.fromkeys(MODES, regular["base"]), {}


def review(period, counts):
    def load(name):
        return read(f"levels_{period}_{name}")
    events, trades, books, windows, stats = map(load, ("events", "trades", "books", "windows", "summary"))
    result = dict(counts=counts, modes={})
    base = books["base-0-0"][-1]
    for mode in MODES:
        fills, years = Counter(), Counter()
        for t in trades[mode]:
            if "event" not in t:
                continue
            item = events[t["entry"][:10]]["events"][t["event"]]
            if mode not in (item["group"], "both") or t["entry"] != item["orders"][1][0]:
                return None
            fills[item["group"]] += 1
            fills["net"] += t["pnl"]
            if item["early_exit"] and t["exit"] == item["orders"][1][1]:
                fills["invalidated"] += 1
        cur = books[mode+"-0-0"][-1]
        delta = {d: cur.get(d, 0)-base.get(d, 0) for d in events}
        for d, v in delta.items():
            years[d[:4]] += v
        if sum(sorted(delta.values())[:-5]) != stats[mode+"-0-0"]["ex_top5"]:
            return None
        result["modes"][mode] = dict(fills=fills, years=years, sensitivity=compare(mode, stats),
            conflict=conflicts(trades["base"], trades[mode]), windows=opportunity(windows[mode])[:3])
    wins = [w for group in windows.values() for w in group if w[2] == "target_reached"]
    result["joint"] = len(disjoint(wins))
    return write(f"levels_{period}_review", result)


def run_period(args):
    period, _, start, end = args
    idx = read("quote_index")
    if idx["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    data = extract(period, idx["days"])
    if not data:
        return None
    counts = prepare(data, period, idx["days"])
    if not counts or not replay(period, start, end, idx["days"], study="levels",
                                modes=MODES, builder=alternatives):
        return None
    return period if review(period, counts) else None


if __name__ == "__main__":
    with Pool(2) as pool:
        print(pool.map(run_period, PERIODS))
