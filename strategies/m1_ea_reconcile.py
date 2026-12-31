"""Account and trade checks against original UTC M1 rows, without replay caches."""
from collections import Counter, defaultdict

import numpy as np

from .m1_account_risk import INITIAL
from .m1_accounts import TARGET, local
from .m1_ea_scenarios import MODES, NAME
from .m1_fixed_clock import read, write
from .m1_market import get_day


def inspect(day, loc, t, balance):
    i, j = loc[t["entry"]], loc[t["exit"]]
    q, s, oz, stop = day.q, t["side"], t["ounces"], t["stop"]
    if not 0 < i <= j <= day.cutoff:
        return None
    price = int(q.op[i])+s*10+(int(q.spread[i-1]) if s > 0 else 0)
    if price != t["price"]:
        return None
    ask = q.spread[i-1:j] if s < 0 else 0
    op = q.op[i:j+1]+ask
    best = (q.high if s > 0 else q.low)[i:j+1]+ask
    worst = (q.low if s > 0 else q.high)[i:j+1]+ask
    stopped = t["fill"] != op[-1]-s*10
    if stop is not None and np.any(s*(worst[:-1]-stop) <= 0):
        return None
    if stopped and not (stop is not None and s*(worst[-1]-stop) <= 0 < s*(op[-1]-stop)
                        and t["fill"] == stop-s*10):
        return None
    cash, volume = np.full(len(op), balance), np.full(len(op), oz)
    previous = {}
    for stamp, amount, px, pnl in t.get("reductions", ()):
        k = loc[stamp]-i
        if (not 0 < k < len(op) or not 0 < amount < volume[k] or px != op[k]-s*10
                or pnl != (s*(px-price)-20)*amount or k in previous):
            return None
        previous[k] = cash[k]+(s*(op[k]-price)-10)*volume[k]
        cash[k:] += pnl
        volume[k:] -= amount
    paid = cash[-1]+(s*(t["fill"]-price)-20)*volume[-1]
    if (volume[-1] != t.get("remaining", oz) or paid != t["balance"]
            or paid-balance != t["pnl"]):
        return None
    top, low = [cash+(s*(x-price)-10)*volume for x in (best, worst)]
    marked = cash[-1]+(s*(op[-1]-price)-10)*volume[-1]
    low[-1], top[-1] = min(marked, paid), max(paid, top[-1] if stopped else marked)
    for k, value in previous.items():
        top[k] = max(top[k], value)
    if oz == 20:
        marks = q.close[i:j]+(q.spread[i:j] if s < 0 else 0)
        hits = np.flatnonzero(cash[:-1]+(s*(marks-price)-30)*volume[:-1] >= TARGET)
        if hits.size and (hits[0]+i+1 != j or stopped):
            return None
    return i, j, top, low, cash


def run():
    books, logs, stats, events = (read(NAME+x) for x in ("books", "trades", "summary", "events"))
    by_day, result = defaultdict(list), {}
    for m in MODES:
        ledger, rows = books[m+"-0-0"], logs[m]
        if any(a["exit"] >= b["entry"] for a, b in zip(rows, rows[1:])):
            return None
        cursor, labels = 0, Counter()
        for number, (a, count) in enumerate(zip(ledger[0], ledger[1], strict=True)):
            group = rows[cursor:cursor+a[7]]
            cursor += a[7]
            if (len({local(t["entry"]) for t in group}) != count or
                    sum(t["pnl"] for t in group) != a[3]):
                return None
            cash = INITIAL
            for t in group:
                stamp = t["entry"]
                if not a[0] <= stamp <= t["exit"] <= a[1]:
                    return None
                if m != "base" and t["ounces"] == 20:
                    plans = events[stamp[:10]]["plans"][m]
                    spec = plans["regular"].get(stamp) or plans["guard"].get(stamp)
                    if not spec or spec[1] != t["side"] or t["exit"] > spec[4]:
                        return None
                    labels[spec[0]] += 1
                    if m == "basket":
                        labels["layers"+str(spec[3])] += 1
                by_day[stamp[:10]].append((m, number, t, cash))
                cash = t["balance"]
        if cursor != len(rows) or not rows:
            return None
        pnl = [t["pnl"] for t in rows if t["ounces"] == 20]
        gain = sum(p for p in pnl if p > 0)
        loss = -sum(p for p in pnl if p < 0)
        result[m] = dict(orders=len(pnl), won=sum(p > 0 for p in pnl), gross=gain,
                         lost=loss, pf=gain/loss if loss else None, tags=labels,
                         partial=sum(bool(t.get("reductions")) for t in rows),
                         micro=len(rows)-len(pnl), gaps=0, daily=0)
    idx = read("quote_index")["days"]
    peaks, drawdowns, lows, starts = {}, Counter(), {}, {}
    for d in sorted(by_day):
        day = get_day(d, idx)
        loc = {stamp: i for i, stamp in enumerate(day.q.stamps)}
        for m, n, t, before in by_day[d]:
            x = inspect(day, loc, t, before)
            if x is None:
                print("Fill mismatch", m, t)
                return None
            i, j, top, low, cash = x
            key, row = (m, n), result[m]
            path = np.maximum.accumulate(np.r_[peaks.get(key, INITIAL), top])[1:]
            drawdowns[key] = max(drawdowns[key], int((path-low).max()))
            lows[key] = min(lows.get(key, INITIAL), int(low.min()))
            peaks[key] = int(path[-1])
            row["gaps"] += int(np.count_nonzero(np.diff(day.times[i:j+1]) != 1))
            date = local(t["entry"])
            start = starts.setdefault((key, date), before)
            if date != local(t["exit"]):
                k = next(h for h in range(1, len(low)) if local(day.q.stamps[i+h]) != date)
                row["daily"] = max(row["daily"], start-int(low[:k].min()))
                start = starts.setdefault((key, local(t["exit"])), int(cash[k-1]))
                low = low[k:]
            row["daily"] = max(row["daily"], start-int(low.min()))
    for m, row in result.items():
        key = m+"-0-0"
        for n, a in enumerate(books[key][0]):
            if (drawdowns[m, n], lows.get((m, n), INITIAL)) != (a[4], a[6]):
                print("Equity mismatch", m, n)
                return None
        if any(row[k] != stats[key][k] for k in ("daily", "gaps")):
            print("Prague or gaps mismatch", m)
            return None
        print(m, row)
    return write(NAME+"audit", result)


if __name__ == "__main__":
    print(run())
