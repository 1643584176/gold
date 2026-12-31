"""Standalone entry streams, with an independent optimistic test of the available times."""
from collections import Counter, defaultdict
from datetime import date, timedelta

import numpy as np

from .m1_accounts import INITIAL, TARGET, limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, order, valid
from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_pass_capacity import unlimited
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_ten_capacity_audit import backward, evaluate


MODES = ("base", "first", "late", "together")


def exit_index(day, row, opposite, end):
    """Exit on loss of the far boundary or a fresh opposing primary signal."""
    side = row["side"]
    for j in range(row["next_index"], min(end, len(day.q.close), day.cutoff-1)):
        bid = int(day.q.close[j])
        cleared = bid+int(day.q.spread[j]) < row["invalid"] if side > 0 else bid > row["invalid"]
        if (cleared or opposite.get(j) == -side) and day.times[j+1]-day.times[j] == 1:
            return j+1
    return None


def sequence(day, rows, mode, *, regular=False):
    out, info = (), []
    q = day.q
    initial = {r["next_index"]-1: r["side"] for r in rows if r["kind"] == "first"}
    for row in rows:
        if mode != "together" and row["kind"] != mode:
            continue
        k, side = row["next_index"], row["side"]
        if regular and day.times[k] < 360:
            continue
        if out and (out[-1][4] >= k or row["start"] <= q.stamps[out[-1][4]]):
            continue
        if row["signal"] != q.stamps[k-1] or day.times[k]-day.times[k-1] != 1:
            return None
        trade = order(day, k, side)
        if not valid(trade):
            continue
        i = exit_index(day, row, initial, trade[4])
        if i is not None:
            past = {j: v for j, v in initial.items() if j < i}
            if exit_index(prefix(day, i), row, past, i) != i:
                return None
            trade = cut(trade, i)
        out += (trade,)
        info.append(dict(kind=row["kind"], start=row["start"], signal=row["signal"],
                         entry=q.stamps[k], side=side, stop=trade[3], exit=q.stamps[trade[4]]))
        if regular:
            break
    return out, info


class Builder:
    def __init__(self, daily):
        self.daily = daily
        self.plan = defaultdict(dict)

    def __call__(self, day, base, distance):
        paths = dict(base=base)
        primary = dict(base=limited(day, base))
        counts = Counter()
        for mode in MODES[1:]:
            options = self.daily[day.date]
            main = sequence(day, options, mode)
            guard = sequence(day, options, mode, regular=True)
            if main is None or guard is None:
                return None
            paths[mode], records = main
            primary[mode], reduced = guard
            self.plan[mode][day.date] = dict(main=records, reduced=reduced)
            counts[mode+"_empty"] += int(not records)
            counts[mode+"_scheduled"] += len(records)
        return paths, dict.fromkeys(MODES, {}), primary, {}, counts


def ceiling(days, daily):
    """Free exits, both directions, immediate reversals, no stops. Not performance."""
    grid = {}
    for d, day in days.items():
        q, n = day.q, day.cutoff
        bid, spread = q.op[1:n+1], q.spread[:n]
        buy, sell = bid+spread+20, bid-20
        data = {}
        for mode in ("first", "together"):
            allowed = [0]*n
            for row in daily[d]:
                if mode == "together" or row["kind"] == "first":
                    allowed[row["next_index"]-1] = 2
            cash = unlimited(buy, sell, allowed)
            if cash != backward(buy.tolist(), sell.tolist(), allowed):
                return None
            data[mode] = 20*cash
        if data["first"] > data["together"]:
            return None
        grid[d] = data
    # Deliberately count any quote day towards minimum days, even when there is no signal.
    limits = {key: evaluate(grid, PERIOD[2], key) for key in ("first", "together")}
    if not all(limits.values()):
        return None
    minute_audit = starts(days, daily, grid)
    if minute_audit is None:
        return None
    return dict(days=grid, results=limits, minutes=minute_audit)


def suffix(day, rows):
    """Independent interval calculation. Enumerate every exit for each candidate open."""
    n, q = day.cutoff, day.q
    sell = q.op[1:n+1].astype(np.int64)-20
    buy = sell+q.spread[:n]+40
    wealth = np.zeros(n, dtype=np.int64)
    values = np.zeros(n, dtype=np.int64)
    for r in reversed(rows):
        k = r["next_index"]-1
        # A free exit at a later open can immediately fund a new position.
        gains = np.maximum(sell[k+1:]-buy[k], sell[k]-buy[k+1:])
        best = max(0, int((20*gains+wealth[k+1:]).max()))
        wealth[:k+1] = np.maximum(wealth[:k+1], best)
        start = q.stamps.index(r["start"])
        values[:start+1] = np.maximum(values[:start+1], best)
    return values


def starts(days, daily, grid):
    """Overlapping opportunities, not a pass rate. Require a full 14-calendar-day horizon."""
    last = date.fromisoformat(max(days))
    count = Counter()
    for d, day in days.items():
        upper = suffix(day, daily[d])
        if int(upper[0]) != grid[d]["together"]:
            return None
        first = date.fromisoformat(d)
        if first+timedelta(days=13) > last:
            continue
        dates = [(first+timedelta(days=i)).isoformat() for i in range(1, 14)]
        remaining = sum(grid[t]["together"] for t in dates if t in grid)
        count["observations"] += day.cutoff
        count["enough"] += int((upper+remaining >= TARGET-INITIAL).sum())
        if not any(daily.get(t) for t in dates):
            last_start = max((day.q.stamps.index(r["start"]) for r in daily[d]), default=-1)
            count["no_signal"] += day.cutoff-last_start-1
    return count


def run():
    source = read("entry_retest_recent")
    if tuple(source["period"]) != PERIOD:
        return None
    builder = Builder(source["signals"])
    name = replay((*PERIOD, 0), study="entry_replay", modes=MODES, builder=builder)
    if not name:
        return None
    logs, books = read(name+"_trades"), read(name+"_books")
    actual = {}
    for mode in MODES[1:]:
        count = Counter()
        for t in logs[mode]:
            plans = builder.plan[mode][t["entry"][:10]]
            record = next((r for group in plans.values() for r in group if r["entry"] == t["entry"]), None)
            if (not record or record["side"] != t["side"] or
                    (t["ounces"] == 20 and (record["stop"] != t["stop"] or record["exit"] < t["exit"]))):
                return None
            count[record["kind"] if t["ounces"] == 20 else "micro"] += 1
        if not count:
            return None
        actual[mode] = count
    print("Filled", actual)
    cap = ceiling(sessions(), source["signals"])
    if not cap:
        return None
    for key, ledger in books.items():
        mode = key.split("-")[0]
        if mode == "base":
            continue
        code = "first" if mode == "first" else "together"
        if any(p > cap["days"][d][code] for d, p in ledger[-1].items()):
            return None
    for m, result in cap["results"].items():
        print(m, result["bound"]["offsets"][0], result["impossible"]["forced"])
    return write(name+"_events", dict(period=PERIOD, plan=builder.plan, actual=actual, ceiling=cap))


if __name__ == "__main__":
    print(run())
