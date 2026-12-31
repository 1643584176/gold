"""Audit the two frozen timing variants. No trading rules or selection by outcomes."""
from collections import Counter, defaultdict

from .m1_chain_context import match
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day
from .m1_recent import PERIOD


def mark(q, k, j, side):
    """Twice cents per ounce. Midquote movement and round-trip costs are separate."""
    a, b = int(q.spread[k-1]), int(q.spread[j-1])
    move = side*(2*int(q.op[j]-q.op[k])+b-a)
    return move, a+b+80


def bucket(case, early, wait):
    if early and wait:
        return "same_exit" if early["exit"] == wait["exit"] else "different_exit"
    if early:
        return "early_only_trigger" if case["observed"] else "early_only_no_trigger"
    return "wait_only" if wait else "neither"


def sensitivity(records, cases, original):
    output = []
    for subdivisions in (1, 2, 4, 10):
        for by_hour in (False, True):
            pairs = match(records, subdivisions=subdivisions, by_hour=by_hour)
            if subdivisions == 1 and not by_hour and pairs != original:
                return None
            clean = [(a, b) for a, b in pairs if all(cases[t]["status"] != "gap" for t in (a, b))]
            groups = []
            for group in zip(*clean):
                groups.append(dict(crossed=sum(cases[t]["observed"] for t in group),
                                   early_cents=sum(cases[t]["early"] for t in group)))
            output.append(dict(subdivisions=subdivisions, by_hour=by_hour, n=len(clean), groups=groups))
    return output


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    signals = read("chain_timing_recent_signals")
    paths = read("chain_timing_recent_paths")
    ctx = read("chain_timing_recent_context")
    if any(tuple(t["period"]) != PERIOD for t in (signals, paths, ctx)):
        return None
    trades = read("chain_timing_recent_0_trades")
    ledger = read("chain_timing_recent_0_summary")
    cases = {r["signal"]: r for r in paths["cases"]}
    if len(cases) != len(paths["cases"]) or list(cases) != [r["signal"] for r in ctx["records"]]:
        return None
    sensitivity_rows = sensitivity(ctx["records"], cases, ctx["pairs"])
    if not sensitivity_rows:
        return None
    fills = {m: {} for m in ("early", "wait")}
    marks = defaultdict(Counter)
    mapping = {}
    for d, rows in signals["days"].items():
        day = get_day(d, index["days"])
        q = day.q
        clock = {s: j for j, s in enumerate(q.stamps)}
        for r in rows:
            if r["kind"] == "turn":
                continue
            k, side = r["next_index"], r["side"]
            if q.stamps[k-1] != r["signal"] or day.times[k]-day.times[k-1] != 1:
                return None
            mapping[q.stamps[k]] = (r["start"], r["kind"], side)
            case = cases[r["start"]]
            if case["status"] == "gap":
                continue
            j = clock[case["exit"]]
            gross, cost = mark(q, k, j, side)
            mode = r["kind"]
            if j <= k or gross-cost != 2*case[mode]:
                return None
            for group in (d[:4], "both"):
                totals = marks[group]
                if mode == "early":
                    totals["opportunities"] += 1
                totals[mode+"_entries"] += 1
                totals[mode+"_gross2"] += gross
                totals[mode+"_cost2"] += cost
    # A wait with no trigger contributes zero movement and zero costs on that opportunity.
    if marks["both"]["opportunities"] != sum(r["status"] != "gap" for r in cases.values()):
        return None
    if marks["both"]["wait_entries"] != sum(r["status"] == "cross" for r in cases.values()):
        return None
    for mode in fills:
        for tr in trades[mode]:
            start, kind, side = mapping[tr["entry"]]
            if kind != mode or side != tr["side"] or start in fills[mode]:
                return None
            fills[mode][start] = tr
    groups = defaultdict(Counter)
    for start, case in cases.items():
        a, b = (rows.get(start) for rows in fills.values())
        label = bucket(case, a, b)
        group = groups[label]
        group["opportunities"] += 1
        gap = case["status"] == "gap"
        group["gap"] += int(gap)
        for mode, tr in (("early", a), ("wait", b)):
            if tr:
                group[mode+"_pnl_cents"] += tr["pnl"]
                if gap:
                    group[mode+"_gap_pnl_cents"] += tr["pnl"]
    for mode in fills:
        if sum(g[mode+"_pnl_cents"] for g in groups.values()) != ledger[mode+"-0-0"]["net"]:
            return None
    return write("chain_timing_recent_review", dict(period=PERIOD, marks=marks, groups=groups,
                                                    sensitivity=sensitivity_rows))


if __name__ == "__main__":
    print(run())
