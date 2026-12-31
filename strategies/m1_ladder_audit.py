"""Reconcile the default account logs against raw bids, including partial exits."""
from collections import Counter, defaultdict

import numpy as np

from .m1_account_risk import INITIAL
from .m1_accounts import TARGET, local
from .m1_execution import net, order
from .m1_fixed_clock import read, write
from .m1_ladder_test import LABEL, MODES
from .m1_market import get_day
from .m1_recent import PERIOD


def matched_reductions(reference, reduced):
    """Only compare trades with identical entry, stop and final exit, for attribution."""
    def key(t):
        return tuple(t[k] for k in ("entry", "side", "price", "stop", "exit", "fill"))
    pnl = {key(t): t["pnl"] for t in reference if t["ounces"] == 20}
    diffs = [t["pnl"]-pnl[key(t)] for t in reduced if "reduce_at" in t and key(t) in pnl]
    return dict(matched=len(diffs), saved=sum(x > 0 for x in diffs),
                gain=sum(x for x in diffs if x > 0), missed=sum(x < 0 for x in diffs),
                cost=sum(x for x in diffs if x < 0))


def reprice(day, idx, t, balance):
    i, j = idx[t["entry"]], idx[t["exit"]]
    s, oz, stop = t["side"], t["ounces"], t["stop"]
    q = day.q
    entry = int(q.op[i])+(int(q.spread[i-1]) if s > 0 else 0)+s*10
    if entry != t["price"] or not 0 < i <= j <= day.cutoff:
        return None
    ask = q.spread[i-1:j] if s < 0 else 0
    op = q.op[i:j+1]+ask
    best = (q.high if s > 0 else q.low)[i:j+1]+ask
    worst = (q.low if s > 0 else q.high)[i:j+1]+ask
    intrabar = t["fill"] != op[-1]-s*10
    if stop is not None and np.any(s*(worst[:-1]-stop) <= 0):
        return None
    if intrabar and not (stop is not None and t["fill"] == stop-s*10
                         and s*(worst[-1]-stop) <= 0 < s*(op[-1]-stop)):
        return None
    volume = np.full(j-i+1, oz)
    settled = np.full(j-i+1, balance)
    if "reduce_at" in t:
        k = idx[t["reduce_at"]]-i
        paid = (s*(int(op[k])-entry)-30)*10
        if (not 0 < k <= j-i or t["remaining"] != 10 or t["reduce_pnl"] != paid
                or t["reduce_fill"] != op[k]-s*10):
            return None
        volume[k:] = 10
        settled[k:] += paid
    final = settled[-1]+(s*(t["fill"]-entry)-20)*volume[-1]
    if final != t["balance"] or final-balance != t["pnl"]:
        return None
    top = settled+(s*(best-entry)-10)*volume
    low = settled+(s*(worst-entry)-10)*volume
    at_open = settled[-1]+(s*(op[-1]-entry)-10)*volume[-1]
    top[-1] = max(final, top[-1] if intrabar else at_open)
    low[-1] = min(final, at_open)
    if "reduce_at" in t:
        top[k] = max(top[k], balance+(s*(op[k]-entry)-10)*20)
    if oz == 20:
        marks = q.close[i:j]+(q.spread[i:j] if s < 0 else 0)
        per_oz = s*(marks-entry)-30
        triggers = np.flatnonzero(settled[:-1]+per_oz*volume[:-1] >= TARGET)
        if triggers.size and (triggers[0]+i+1 != j or intrabar):
            return None
        if "reduce_at" in t:
            hits = np.flatnonzero(per_oz >= s*(entry-stop)+30)
            if not hits.size or hits[0]+1 != k:
                return None
    return i, j, top, low, settled


def run():
    name = LABEL+"_"+PERIOD[0]+"_0_"
    ledgers, logs, stats, windows, events = (read(name+k) for k in
        ("books", "trades", "summary", "windows", "events"))
    idx = read("quote_index")["days"]
    base = read("base_recent_plans")
    orders = defaultdict(list)
    result = {}
    for mode in MODES:
        key = mode+"-0-0"
        book = ledgers[key]
        cursor = 0
        for n, (account, count) in enumerate(zip(book[0], book[1], strict=True)):
            rows = logs[mode][cursor:cursor+account[7]]
            cursor += account[7]
            if (sum(t["pnl"] for t in rows) != account[3]
                    or len({local(t["entry"]) for t in rows}) != count):
                return None
            balance = INITIAL
            for t in rows:
                if not account[0] <= t["entry"] <= t["exit"] <= account[1]:
                    return None
                orders[t["entry"][:10]].append((mode, n, t, balance))
                balance = t["balance"]
        if cursor != len(logs[mode]):
            return None
        daily = book[-1]
        diffs = sorted(((p-ledgers["base-0-0"][-1][d], d) for d, p in daily.items()), reverse=True)
        wins = {r[0][:10] for r in windows[mode] if r[2] == "target_reached"}
        if mode == "base":
            original = wins
        result[mode] = dict(trades=cursor, top5=diffs[:5], new=sorted(wins-original),
                            lost=sorted(original-wins), year=Counter(), sides=Counter(),
                            daily=0, gaps=0, split_crossings=0, exits=Counter())
        if mode.endswith("half"):
            ref = "base" if mode == "half" else mode.removesuffix("_half")
            result[mode]["matched"] = matched_reductions(logs[ref], logs[mode])
        for delta, d in diffs:
            result[mode]["year"][d[:4]] += delta
    peaks, drawdowns, floors, opening = {}, Counter(), {}, {}
    for d in sorted(orders):
        day = get_day(d, idx)
        stamps = day.q.stamps
        loc = {v: i for i, v in enumerate(stamps)}
        for m, n, t, balance in orders[d]:
            raw = reprice(day, loc, t, balance)
            if raw is None:
                print("Fill mismatch", m, t)
                return None
            i, j, top, low, settled = raw
            row, key = result[m], (m, n)
            row["gaps"] += int(np.count_nonzero(np.diff(day.times[i:j+1]) != 1))
            peak = np.maximum.accumulate(np.r_[peaks.get(key, INITIAL), top])[1:]
            peaks[key] = int(peak[-1])
            floors[key] = min(floors.get(key, INITIAL), int(low.min()))
            drawdowns[key] = max(drawdowns[key], int((peak-low).max()))
            date = local(t["entry"])
            start = opening.setdefault((m, n, date), balance)
            if date != local(t["exit"]):
                k = next(h for h in range(1, j-i+1) if local(stamps[i+h]) != date)
                row["daily"] = max(row["daily"], start-int(low[:k].min()))
                start = opening.setdefault((m, n, local(t["exit"])), int(settled[k-1]))
                low = low[k:]
                row["split_crossings"] += int("reduce_at" in t)
            row["daily"] = max(row["daily"], start-int(low.min()))
            if m == "reverse" and t["entry"] in events[d]["plans"][m]["added"] and t["ounces"] == 20:
                side = "buy" if t["side"] == 1 else "sell"
                row["sides"][side] += 1
                row["sides"][side+"_net"] += t["pnl"]
                # Attribution only. The hypothetical extension may overlap another order.
                signal = any(r[0] == t["exit"] for r in base[d].get("both", base[d]["base"]))
                hold = order(day, i, t["side"])
                if not signal and (t["exit"] != stamps[hold[4]] or t["pnl"] != net(hold)):
                    return None
                group = "handoff" if signal else "normal"
                row["exits"][group] += 1
                row["exits"][group+"_actual"] += t["pnl"]
                row["exits"][group+"_hold"] += net(hold)
    for m, row in result.items():
        key = m+"-0-0"
        for n, a in enumerate(ledgers[key][0]):
            if (drawdowns[m, n], floors.get((m, n), INITIAL)) != (a[4], a[6]):
                print("Equity mismatch", m, n)
                return None
        if any(row[k] != stats[key][k] for k in ("daily", "gaps")):
            print("Midnight mismatch", m)
            return None
    print("Reconciled", sum(r["trades"] for r in result.values()), "positions")
    return write(name+"audit", result)


if __name__ == "__main__":
    print(run())
