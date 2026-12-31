"""Explain the 14-day hurdle with hindsight bounds. Never create executable signals."""
from collections import defaultdict
from statistics import median

from .m1_accounts import INITIAL, TARGET, local
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day


def bounds(day, trades):
    """Optimistic Bid ranges only. Permit the extremes of every available candle."""
    q = day.q
    cap = day.cutoff
    if not 0 < cap < len(q.stamps):
        return None
    terminal = int(q.op[cap])
    high = max(terminal, int(max(q.high[:cap])))
    low = min(terminal, int(min(q.low[:cap])))
    indices = [q.stamps.index(t["entry"]) for t in trades]
    fixed = 0
    for i, j, t in zip(indices, indices[1:]+[cap], trades, strict=True):
        if i >= j:
            return None
        start, end = int(q.op[i]), int(q.op[j])
        # Permit either side, a frictionless exit and the next entry at the same open.
        best = max(end-start, start-end, int(q.high[i:j].max())-start, start-int(q.low[i:j].min()))
        fixed += best*t["ounces"]
    # The same day's full range is counted again for every fill, even if impossible.
    return fixed, (high-low)*sum(t["ounces"] for t in trades)


def run():
    idx = read("quote_index")
    if idx["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    accounts, counts, _, _, peaks, _ = read("base_ten_books")["base-0-0"]
    trades = read("base_ten_trades")
    cursor, records = 0, []
    for row, n, peak in zip(accounts, counts, peaks, strict=True):
        fills = trades[cursor:cursor+row[7]]
        cursor += len(fills)
        if (sum(t["pnl"] for t in fills) != row[3]
                or len({local(t["entry"]) for t in fills}) != n):
            return None
        if row[2] == "pending":
            continue
        by_day = defaultdict(list)
        for t in fills:
            by_day[t["entry"][:10]].append(t)
        fixed = free = 0
        for d, group in by_day.items():
            pair = bounds(get_day(d, idx["days"]), group)
            if not pair:
                return None
            fixed += pair[0]
            free += pair[1]
        positive = sum(max(t["pnl"], 0) for t in fills)
        if not row[3] <= positive <= fixed <= free:
            print("Bound mismatch", row[0])
            return None
        records.append(dict(start=row[0], end=row[1], status=row[2], net=row[3], days=n,
                            fills=len(fills), positive=positive, peak=peak,
                            fixed_entry=fixed, full_ranges=free))
    if cursor != len(trades):
        return None
    groups = {}
    for label, rows in (("all", records), ("before_2025", [r for r in records if r["start"][:4] < "2025"]),
                        ("recent", [r for r in records if r["start"][:4] >= "2025"]),
                        ("timeouts", [r for r in records if r["status"] == "failed_timeout"])):
        cols = ("net", "positive", "peak", "fixed_entry", "full_ranges")
        groups[label] = dict(n=len(rows), thresholds={k: sum(r[k] >= TARGET-INITIAL for r in rows) for k in cols},
                             medians={k: median(r[k] for r in rows) for k in (*cols, "days", "fills")})
    print(groups, flush=True)
    return write("base_ten_hurdle", dict(summary=groups, accounts=records))


if __name__ == "__main__":
    print(run())
