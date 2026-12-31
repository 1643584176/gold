"""Fixed baseline dates and fills, one hindsight-selected flat-period trade per day."""
from collections import Counter, defaultdict

import numpy as np

from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day
from .m1_pass_capacity import TARGET
from .m1_ten_capacity_audit import available_days
from .m1_vbt_levels import signatures


PARTS = ("before", "between", "after", "empty", "any")


def opportunity(day, start, end):
    """Entire interval is flat. Include both endpoints, never a booked minute."""
    if start >= end:
        return None
    q = day.q
    sell = q.op[start:end+1]-20
    buy = q.op[start:end+1]+q.spread[start-1:end]+20
    # For each sale keep the least previous ask. Reverse both for covering shorts.
    up = sell[1:]-np.minimum.accumulate(buy[:-1])
    down = np.maximum.accumulate(sell[:-1])-buy[1:]
    if max(up.max(), down.max()) <= 0:
        return None
    if up.max() >= down.max():
        j = int(np.argmax(up))+1
        k, side = int(np.argmin(buy[:j])), 1
        gain = sell[j]-buy[k]
    else:
        j = int(np.argmax(down))+1
        k, side = int(np.argmax(sell[:j])), -1
        gain = sell[k]-buy[j]
    gap = bool(np.any(np.diff(day.times[start+k-1:start+j+1]) != 1))
    return dict(entry=q.stamps[start+k], exit=q.stamps[start+j], side=side,
                net=int(gain)*20, gap=gap)


def timeline(day, logs):
    q, cursor = day.q, 1
    loc = {stamp: n for n, stamp in enumerate(q.stamps)}
    rows = []
    for fill in logs:
        i, j = loc[fill["entry"]], loc[fill["exit"]]
        if not cursor <= i <= j <= day.cutoff:
            return None
        name = "before" if cursor == 1 else "between"
        rows.append((name, opportunity(day, cursor, i-1)))
        side = fill["side"]
        marks = q.close[i:j]+(q.spread[i:j] if side < 0 else 0)
        marked = (side*(marks-fill["price"])-30)*fill["ounces"]
        rows.append(("booked", dict(net=fill["pnl"], peak=int(marked.max(initial=0)))))
        cursor = j+1
    rows.append(("after" if logs else "empty", opportunity(day, cursor, day.cutoff)))
    return rows


def needed(amount, extras):
    if amount >= TARGET:
        return 0
    for n, gain in enumerate(sorted(extras, reverse=True), 1):
        amount += gain
        if amount >= TARGET:
            return n
    return None


def explain(days):
    """Compare only fixed exits and an extra permissive pre-exit close test."""
    past = defaultdict(list)
    output = {k: dict(settled=None, marked=None, best=0, best_mark=0) for k in PARTS}
    bank = 0
    for events in days:
        best = Counter()
        for tag, entry in events:
            if entry is None:
                continue
            net, peak = 0, 0
            if tag == "booked":
                net, peak = entry["net"], entry["peak"]
            else:
                best[tag] = max(best[tag], entry["net"])
                best["any"] = max(best["any"], entry["net"])
            for k, row in output.items():
                choices = past[k]+[best[k]]
                for field, cap, amount in (("settled", "best", bank+net),
                                           ("marked", "best_mark", bank+max(net, peak))):
                    row[cap] = max(row[cap], amount+sum(choices))
                    n = needed(amount, choices)
                    if n is not None and (row[field] is None or row[field] > n):
                        row[field] = n
            bank += net
        for k in PARTS:
            past[k].append(best[k])
    return bank, output


def run():
    idx = read("quote_index")
    if idx["files"] != signatures(FILES):
        return None
    logs, accounts = read("base_ten_trades"), read("base_ten_books")["base-0-0"][0]
    sessions = {k: k for k in read("base_ten_plans")}
    cursor, rows, days = 0, [], {}
    for pos, a in enumerate(accounts):
        trades = logs[cursor:cursor+a[7]]
        cursor += len(trades)
        if a[2] != "failed_timeout":
            continue
        by_date = defaultdict(list)
        for trade in trades:
            by_date[trade["entry"][:10]].append(trade)
        dates = available_days(sessions, a, accounts[pos-1] if pos else None)
        if not by_date.keys() <= set(dates):
            return None
        for d in dates:
            if d in days:
                return None
            days[d] = timeline(get_day(d, idx["days"]), by_date[d])
            if days[d] is None:
                return None
        bank, caps = explain([days[d] for d in dates])
        if bank != a[3] or any(v["best"] > caps["any"]["best"] for v in caps.values()):
            return None
        rows.append(dict(start=a[0], end=a[1], net=bank, dates=dates, limits=caps))
    if cursor != len(logs):
        return None
    for k in PARTS:
        print(k, {col: Counter(a["limits"][k][col] for a in rows) for col in ("settled", "marked")})
    return write("ten_flat_slots", dict(accounts=rows, days=days))


if __name__ == "__main__":
    print(run())
