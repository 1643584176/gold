"""Continuous accounts and independent rolling windows for the cross-day revisit."""
import json
from datetime import timedelta

from .m1_accounts import defensive, limited, reset_if_due
from .m1_clock_replay import PERIODS
from .m1_execution import annotated, costlier, cut, order, valid
from .m1_fixed_clock import read, write
from .m1_lot_size import SizeBook, summary
from .m1_market import FILES, get_day, parse_start
from .m1_recover31 import paired
from .m1_window_ceiling import opportunity, rolling


MODES = ("base", "solo", "hold", "guard")
COSTS = (0, 20, 40)


def merge(day, base, additions):
    """Original signals win ties. A skipped regular order cancels dependent retries."""
    result, chosen = [], {}
    cancelled = False
    events = [(tr[0], 0, i, tr) for i, tr in enumerate(base)]
    events.extend((tr[0], 1, i, tr) for i, tr in additions)
    for k, new, i, tr in sorted(events, key=lambda x: x[:3]):
        if not new and cancelled:
            continue
        if result and k <= result[-1][4]:
            if not new and day.times[k] >= 360:
                cancelled = True
            continue
        if new:
            chosen[day.q.stamps[k]] = i
        result.append(tr)
    return tuple(result), chosen


def build(day, base, rows):
    plans, tags = dict(base=base), dict(base={})
    held, guarded = [], []
    for i, r in enumerate(rows):
        if "orders" not in r:
            continue
        k = r["k"]
        tr = order(day, k, r["direction"])
        end = day.q.stamps.index(r["orders"][1][1])
        # A stop inside the entry minute is a real loss. A voluntary exit needs a close.
        voluntary = r.get("early_exit", r.get("invalidated", False))
        if not valid(tr) or not k <= end <= tr[4] or (voluntary and end == k):
            return None
        guard = cut(tr, end) if voluntary else tr
        if [list(x) for x in annotated(day, (tr, guard))] != r["orders"]:
            return None
        held.append((i, tr))
        guarded.append((i, guard))
    for mode in MODES[1:]:
        plans[mode], tags[mode] = merge(day, () if mode == "solo" else base,
                                        held if mode == "hold" else guarded)
    # A morning order cannot suppress the first regular signal on a defensive day.
    first = next(((i, t) for i, t in guarded if day.times[t[0]] >= 360), None)
    regular = dict.fromkeys(MODES, limited(day, base))
    regular["solo"] = (first[1],) if first else ()
    special = {day.q.stamps[first[1][0]]: first[0]} if first else {}
    return plans, tags, regular, special


def replay(period, start, end, index, *, study="revisit", modes=MODES, builder=build, source=None):
    plans = read(f"base_{period}_plans")
    events = read(f"{source or study}_{period}_events")
    if list(plans) != sorted(d for d in index if start <= d < end) or list(plans) != list(events):
        return None
    begin = parse_start(start)
    books = {(m, i, c): SizeBook(begin+timedelta(days=i), 20, c, log=i == c == 0)
             for m in modes for i in range(14) for c in COSTS}
    primary, selection = {}, {}
    last = None

    def regular_plan(day, base, modes, cost):
        if not cost:
            return primary
        return {m: tuple(costlier(t, cost) for t in primary[m]) for m in modes}

    def planner(day, base, info, modes):
        nonlocal primary, last
        d, last = day.date, parse_start(day.last)
        now = parse_start(d)
        result = builder(day, base, events[d]["events"])
        if not result:
            print("Repricing mismatch", d)
            return None
        paths, tags, primary, special = result
        chosen = selection[d] = {}
        priced = {}
        for (m, i, c), book in books.items():
            if now.date() < book.start.date():
                continue
            reset_if_due(book, now)
            reduced = defensive(book, now) or book.finishing
            seq = primary[m] if reduced else paths[m]
            key = m, reduced, c
            if key not in priced:
                priced[key] = tuple(costlier(t, c) for t in seq) if c else seq
            n = len(book.log) if book.log is not None else None
            if not book.step(day, now, priced[key], {}):
                print("Failure", d, m, i, c)
                return None
            if n is not None:
                markers = (special if m == "solo" else {}) if reduced else tags[m]
                chosen[m] = dict(regular_only=reduced, planned=list(tags[m].values()))
                for t in book.log[n:]:
                    if t["entry"] in markers and t["ounces"] == 20:
                        t["event"] = markers[t["entry"]]
                        row = events[d]["events"][t["event"]]
                        planned = row["orders"][0 if m == "hold" else 1]
                        if (t["side"] != row["direction"] or t["stop"] != planned[-1]
                                or t["exit"] > planned[1]):
                            print("Fill mismatch", d, m, t)
                            return None
                    elif m == "solo" and t["ounces"] == 20:
                        return None
        return paths

    records = ((get_day(d, index), row) for d, row in plans.items())
    windows = rolling(records, modes=modes, planner=planner, regular_plan=regular_plan,
                      book_factory=lambda now, mode: SizeBook(now, 20))
    if not windows:
        return None
    baseline = read(f"base_{period}_books")
    if (json.loads(json.dumps(windows["base"], default=int)) != read(f"base_{period}_windows")
            or books["base", 0, 0].log != read(f"base_{period}_trades")):
        print("Window or fill mismatch", period)
        return None
    ledgers, stats, logs = {}, {}, {}
    for (m, i, c), book in books.items():
        book.finish(last, "pending")
        if (sum(book.daily.values()) != sum(a[3] for a in book.accounts)
                or book.worst != max(a[5] for a in book.accounts)
                or any(a[2] == "target_reached" and (a[3] < 1_000_000 or count < 4)
                       for a, count in zip(book.accounts, book.counts, strict=True))):
            print("Account mismatch", period, m, i, c)
            return None
        key = f"{m}-{i}-{c}"
        ledgers[key] = [*book.record(), book.peaks, book.daily]
        if m == "base" and json.loads(json.dumps(ledgers[key], default=int)) != baseline[key]:
            print("Frozen ledger mismatch", period, key)
            return None
        stats[key] = dict(summary(book), **paired(books["base", i, c].daily, book.daily))
        if book.log is not None:
            if sum(t["pnl"] for t in book.log) != sum(book.daily.values()):
                return None
            logs[m] = book.log
            print(period, m, stats[key], opportunity(windows[m])[:3],
                  sum("event" in t for t in book.log), flush=True)
    for key, data in (("books", ledgers), ("windows", windows), ("trades", logs),
                      ("selection", selection), ("summary", stats)):
        write(f"{study}_{period}_{key}", data)
    return True


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for period, _, start, end in PERIODS:
        if not replay(period, start, end, index["days"]):
            return None
    return True


if __name__ == "__main__":
    print(run())
