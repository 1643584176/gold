"""Reprice each default scenario directly from raw quotes and closed-fill records."""
from collections import Counter, defaultdict

import numpy as np

from .m1_accounts import INITIAL, TARGET, local
from .m1_ea_scenarios import context, references, signals
from .m1_ea_sizing import FAMILIES, NAME
from .m1_fixed_clock import read, write
from .m1_idle_swing import prepare
from .m1_lot_size import fill
from .m1_market import get_day, prefix


def load(tag, name=NAME, families=FAMILIES):
    return {k: v for f in families for k, v in read(name+f+"_"+tag).items()}


def check(day, loc, row, before):
    q = day.q
    start, end = loc[row["entry"]], loc[row["exit"]]
    if not 0 < start <= end <= day.cutoff:
        return None
    length = end-start+1
    # Add each open, intrabar extreme and close independently for each matched fill.
    pre, high, low, mark, realized = np.full((5, length), before, dtype=np.int64)
    qty, signed = np.zeros((2, length), dtype=np.int64)
    buy = row["legs"][0][2] > 0
    for entry, exit_at, s, size, price, out, pnl in row["legs"]:
        i, j = loc[entry], loc[exit_at]
        if not start <= i <= j <= end or size < 1 or s not in (-1, 1):
            return None
        a, b = i-start, j-start
        if price != q.op[i]+(q.spread[i-1] if s > 0 else 0)+s*10:
            return None
        if pnl != (s*(out-price)-20)*size:
            return None
        ask = q.spread[i-1:j] if s < 0 else 0
        at_open = (s*(q.op[i:j+1]+ask-price)-10)*size
        pre[a+1:b+1] += at_open[1:]
        pre[b+1:] += pnl
        realized[b+1:] += pnl
        for target, field in ((high, q.high if buy else q.low), (low, q.low if buy else q.high)):
            target[a:b] += ((s*(field[i:j+1]+ask-price)-10)*size)[:-1]
            target[b:] += pnl
        mark[a:b] += (s*(q.close[i:j]+(q.spread[i:j] if s < 0 else 0)-price)-30)*size
        mark[b:] += pnl
        stop_bid = out+s*10-(int(q.spread[j-1]) if s < 0 else 0)
        intrabar = stop_bid != q.op[j]
        if intrabar:
            if j != end or not q.low[j] <= stop_bid <= q.high[j]:
                return None
            edge = q.high[j] if buy else q.low[j]
            high[b] += (s*(edge-stop_bid)+20)*size
        qty[a:b+int(intrabar)] += size
        signed[a:b+int(intrabar)] += size*s
    top = np.maximum(pre, high)
    bottom = np.minimum(pre, low)
    hits = np.flatnonzero(mark[:-1] >= TARGET)
    if (int(mark[-1]) != row["balance"] or row["balance"]-before != row["pnl"]
            or int(bottom.min()) != row["low"] or int(qty.max()) != row["gross"]
            or int(np.abs(signed).max()) != row["net"]
            or (row["label"] != "micro" and (bool(hits.size) != row["target"]
                or (hits.size and hits[0] != length-2)))):
        return None
    return top, bottom, realized


def audit(name=NAME, direction=1, families=FAMILIES):
    stats, logs, books = (load(tag, name, families) for tag in ("stats", "logs", "books"))
    source, offsets = read("base_recent_plans"), read("quote_index")["days"]
    orders, summary = defaultdict(list), {}
    for m, rows in logs.items():
        accounts, counts = books[m+"-0-0"][:2]
        cursor = 0
        if any(t["exit"] >= u["entry"] for t, u in zip(rows, rows[1:])):
            return None
        for n, (account, count) in enumerate(zip(accounts, counts, strict=True)):
            cash = INITIAL
            group = rows[cursor:cursor+account[-1]]
            cursor += account[-1]
            for t in group:
                if not (account[0] == t["account"] <= t["entry"] <= t["exit"] <= account[1]):
                    return None
                orders[t["entry"][:10]].append((m, n, cash, t))
                cash = t["balance"]
            if (cash-INITIAL != account[3] or len({local(t["entry"]) for t in group}) != count
                    or (account[2] == "target_reached" and (count < 4 or cash < TARGET))):
                return None
        if cursor != len(rows):
            return None
        summary[m] = dict(groups=cursor, legs=sum(len(t["legs"]) for t in rows),
                          gaps=0, daily=0, leverage20=0, layered=0, hedge=0)
    refs = references()
    peaks, drops, minima, opening = {}, Counter(), {}, {}
    for d, trades in sorted(orders.items()):
        day = get_day(d, offsets)
        loc = {t: i for i, t in enumerate(day.q.stamps)}
        originals = {t[0]: t for t in prepare(day, source[d])}
        ctx = context(day, refs)
        events = signals(day, ctx)
        # Check a fresh cutoff for each distinct family on this day, including raw H1 availability.
        for family, candidates in events.items():
            if candidates:
                k = max(candidates)
                if signals(prefix(day, k), ctx)[family] != candidates:
                    return None
        for m, n, cash, t in trades:
            key, record = (m, n), summary[m]
            i, j = loc[t["entry"]], loc[t["exit"]]
            date = local(t["entry"])
            start = opening.setdefault((key, date), cash)
            if t["label"] == "base":
                tr = originals[i]
                loss = tr[1]*(tr[2]-tr[3])+30
                oz = 20 if m == "fixed" else (cash*int(m[4:])//10000)//loss
                expected = fill(tr, oz, cash, start)
                if oz != t["unit"] or expected != (j, t["legs"][0][5], t["pnl"], t["target"]):
                    print("Original order mismatch", m, d, i)
                    return None
            elif not (m == "fixed" or m.startswith("base")):
                family = "basket" if m.startswith("basket") else "trend" if m.startswith("trend") else "grid"
                if i not in events[family] or direction*events[family][i][1] != t["legs"][0][2]:
                    return None
            found = check(day, loc, t, cash)
            if found is None:
                print("Reprice mismatch", m, t)
                return None
            top, low, realized = found
            record["layered"] += int(len({leg[0] for leg in t["legs"]}) > 1)
            record["hedge"] += int(len({leg[2] for leg in t["legs"]}) > 1)
            record["leverage20"] += int(t["gross"]*t["legs"][0][4] > cash*20)
            record["gaps"] += int(np.count_nonzero(np.diff(day.times[i:j+1]) != 1))
            peak = np.maximum.accumulate(np.r_[peaks.get(key, INITIAL), top])[1:]
            peaks[key] = int(peak[-1])
            drops[key] = max(drops[key], int((peak-low).max()))
            minima[key] = min(minima.get(key, INITIAL), int(low.min()))
            if date != local(t["exit"]):
                k = next(h for h in range(1, len(low)) if local(day.q.stamps[i+h]) != date)
                record["daily"] = max(record["daily"], start-int(low[:k].min()))
                start = opening.setdefault((key, local(t["exit"])), int(realized[k]))
                low = low[k:]
            record["daily"] = max(record["daily"], start-int(low.min()))
    for m, row in summary.items():
        key = m+"-0-0"
        if any(stats[key][k] != row[k] for k in ("gaps", "daily")):
            print("Midnight mismatch", m, row)
            return None
        for n, a in enumerate(books[key][0]):
            if (drops[m, n], minima.get((m, n), INITIAL)) != (a[4], a[6]):
                print("Account path mismatch", m, n)
                return None
    print("Verified", len(summary), sum(r["groups"] for r in summary.values()))
    return write(name+"audit", summary)


if __name__ == "__main__":
    print(audit())
