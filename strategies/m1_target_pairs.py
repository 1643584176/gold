"""Audit identical frozen fills under different starting balances, counting each entry once."""
from collections import Counter
from datetime import timedelta
import json

import numpy as np

from .m1_accounts import TARGET, defensive, limited, reset_if_due
from .m1_execution import net, restore
from .m1_fixed_clock import read, write
from .m1_idle_swing import prepare
from .m1_lot_size import SizeBook
from .m1_market import FILES, get_day, parse_start
from .m1_ten_year import PERIOD


def record(day, tr, trade):
    if (tr[1], tr[2], tr[3]) != (trade["side"], trade["price"], trade["stop"]):
        return None
    needed = TARGET-(trade["balance"]-trade["pnl"])
    hit = np.flatnonzero(tr[7] >= needed)
    j = tr[0]+int(hit[0])+1 if hit.size else tr[4]
    if trade["exit"] != day.q.stamps[j] or (not hit.size and trade["pnl"] != net(tr)):
        return None
    return dict(needed=needed, trigger=bool(hit.size), exit=trade["exit"], pnl=trade["pnl"])


def study():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    begin = parse_start(PERIOD[2])
    books = {(m, n): SizeBook(begin+timedelta(days=n), 20, log=True)
             for m in ("base", "wait") for n in range(14)}
    study_name = "after_morning_ten_0"
    changes = read(study_name+"_events")
    events, matched, counts = {}, {}, Counter()
    last = None
    for d, row in read("base_ten_plans").items():
        day = get_day(d, index["days"])
        now, last = parse_start(d), parse_start(day.last)
        base = prepare(day, row)
        if not base:
            return None
        wait = base
        change = changes.get(d)
        if change and change["changed"]:
            wait = restore(day, [change["early"], *change["wait"]])
            if not wait:
                return None
        source = {day.q.stamps[t[0]]: t for t in base}
        by_entry = {s: {} for s in source}
        same_offset = {s: {} for s in source}
        for (mode, offset), book in books.items():
            if now.date() < book.start.date():
                continue
            reset_if_due(book, now)
            plan = wait if mode == "wait" else base
            if defensive(book, now) or book.finishing:
                plan = limited(day, base)
            n = len(book.log)
            if not book.step(day, now, plan, {}):
                return None
            for t in book.log[n:]:
                if t["ounces"] != 20:
                    continue
                stamp = t["entry"]
                tr = next(u for u in plan if day.q.stamps[u[0]] == stamp)
                if stamp not in source or tr[:6] != source[stamp][:6]:
                    continue
                observation = record(day, source[stamp], t)
                if not observation:
                    return None
                if mode == "base":
                    by_entry[stamp][offset] = observation
                elif offset in by_entry[stamp]:
                    reference = by_entry[stamp][offset]
                    same_offset[stamp][offset] = (reference, observation)
        for stamp, rows in by_entry.items():
            pairs = same_offset[stamp]
            if pairs:
                counts["matched_entries"] += 1
                different = {n: pair for n, pair in pairs.items()
                             if pair[0]["trigger"] != pair[1]["trigger"]}
                if different:
                    counts["matched_different"] += 1
                    counts["matched_opposite"] += int(any(a["pnl"]*b["pnl"] < 0
                                                          for a, b in different.values()))
                    tr = source[stamp]
                    peak = int(tr[7].argmax())
                    matched[stamp] = dict(peak=int(tr[7][peak]), marked=day.q.stamps[tr[0]+peak],
                                          results=different)
            if len(rows) < 2:
                continue
            counts["shared"] += 1
            if len({r["trigger"] for r in rows.values()}) < 2:
                continue
            tr = source[stamp]
            counts["different_gate"] += 1
            counts["opposite_results"] += int(min(r["pnl"] for r in rows.values()) < 0
                                               < max(r["pnl"] for r in rows.values()))
            peak = int(tr[7].argmax())
            events[stamp] = dict(side=tr[1], price=tr[2], stop=tr[3], full=net(tr),
                                 peak=int(tr[7][peak]), marked=day.q.stamps[tr[0]+peak],
                                 results=rows)
    frozen = read(study_name+"_books")
    for (mode, i), book in books.items():
        book.finish(last, "pending")
        ledger = [*book.record(), book.peaks, book.daily]
        if json.loads(json.dumps(ledger, default=int)) != frozen[f"{mode}-{i}-0"]:
            print("Ledger mismatch", mode, i)
            return None
    write("base_ten_target_pairs", dict(counts=counts, events=events, matched=matched))
    return counts


if __name__ == "__main__":
    print(study())
