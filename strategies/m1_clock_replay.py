"""Replay the frozen 20 oz plan on matched clocks, with separate ledgers and logs."""
import json
from datetime import timedelta

from .m1_accounts import defensive, limited, reset_if_due
from .m1_baseline import generate
from .m1_execution import costlier
from .m1_lot_size import SizeBook, summary
from .m1_ftmo_breaks import CALENDAR
from .m1_market import FILES, get_day, parse_start, quote_index
from .m1_recover31 import paired
from .m1_utc_market import (COMMON, END, OUTPUT, START, build_index, capped, deadline,
                            utc_day, utc_stamp, write)
from .m1_window_ceiling import opportunity, rolling


PERIODS = (("early", START, "2017-01-01", "2020-01-01"),
           ("main", "2019-10-01", "2020-01-01", END))


def replay(days, plans, start, name, *, exit_plan=None, writer=write):
    begin = parse_start(start)
    books = {(n, c): SizeBook(begin+timedelta(days=n), 20, c, log=n == c == 0)
             for n in range(14) for c in (0, 20, 40)}

    def planner(day, base, info, modes):
        now = parse_start(day.date)
        priced, alternatives = {0: base}, {}
        for (offset, cost), book in books.items():
            if now.date() < book.start.date():
                continue
            reset_if_due(book, now)
            if cost not in priced:
                priced[cost] = tuple(costlier(t, cost) for t in base)
            if cost not in alternatives:
                alternatives[cost] = exit_plan(day, priced[cost]) if exit_plan else priced[cost]
            if defensive(book, now):
                seq = limited(day, priced[cost])
            else:
                seq = priced[cost] if book.finishing else alternatives[cost]
            if not book.step(day, now, seq, {}):
                print("Ledger mismatch", day.date, offset, cost)
                return None
        return {"base": alternatives[0]}

    records = ((days[d], row) for d, row in plans.items())
    windows = rolling(records, modes=("base",), planner=planner,
                      book_factory=lambda now, mode: SizeBook(now, 20))
    if not windows:
        return None
    results, stats = {}, {}
    last = parse_start(days[max(plans)].last)
    for (n, c), book in books.items():
        book.finish(last, "pending")
        if (sum(book.daily.values()) != sum(a[3] for a in book.accounts)
                or book.worst != max(a[5] for a in book.accounts)
                or any(a[2] == "target_reached" and (a[3] < 1_000_000 or count < 4)
                       for a, count in zip(book.accounts, book.counts, strict=True))):
            print("Account audit failed", name, n, c)
            return None
        key = f"base-{n}-{c}"
        results[key] = [*book.record(), book.peaks, book.daily]
        stats[key] = summary(book)
    default = books[0, 0]
    if sum(t["pnl"] for t in default.log) != sum(default.daily.values()):
        return None
    writer(name+"_books", results)
    writer(name+"_trades", default.log)
    writer(name+"_windows", windows["base"])
    metrics = dict(stats=stats, windows=opportunity(windows["base"])[:3],
                   days=len(plans), fills=len(default.log))
    writer(name+"_summary", metrics)
    print(name, stats["base-0-0"], metrics["windows"], flush=True)
    return default.daily


def run_view(dates, start, end, name, *, common=True):
    days, delayed = {}, {}
    for day in dates:
        if day is None:
            return None
        if day.cutoff == 0:  # Closed weekends and isolated post-session reopenings.
            continue
        if common:
            day = capped(day)
            hard = deadline(day.date)
            # Follow session() on missing minutes, including the legacy Friday delays.
            # Record lateness and reject unavailable or calendar-closed openings.
            if (day.cutoff == len(day.times)
                    or CALENDAR.phase(day.q.stamps[day.cutoff]) == "closed"):
                print("Missing scheduled quote", name, day.date)
                return None
            if day.times[day.cutoff] != min(COMMON, hard):
                delayed[day.date] = day.q.stamps[day.cutoff]
        days[day.date] = day
    print("Delayed exits", name, delayed, flush=True)
    write(name+"_delays", delayed)
    plans = generate(days.values(), start=start)
    if not plans or set(plans) != {d for d in days if start <= d < end}:
        print("Incomplete plans", name)
        return None
    print(write(name+"_plans", plans), len(plans), flush=True)
    return replay(days, plans, start, name)


def run_side(utc):
    # The control also rebuilds its index, outside the legacy cache.
    index = build_index() if utc else quote_index(FILES, OUTPUT/"raw_index.json")
    if not index:
        return
    if utc:
        write("index", index)
    load = utc_day if utc else get_day
    for period, warmup, start, end in PERIODS:
        dates = (load(d, index) for d in sorted(index) if warmup <= d < end)
        name = ("utc_" if utc else "raw_")+period
        if not run_view(dates, start, end, name):
            return
    return True


def legacy():
    """Optional reproduction of the original schedule and uncorrected timestamps."""
    index = quote_index(FILES, OUTPUT/"raw_index.json")
    _, warmup, start, end = PERIODS[1]
    dates = (get_day(d, index) for d in sorted(index) if warmup <= d < end)
    return run_view(dates, start, end, "legacy_main", common=False)


def contrast():
    def load(clock, period, suffix):
        path = OUTPUT/(clock+"_"+period+"_"+suffix+".json")
        return json.loads(path.read_text(encoding="utf-8"))

    def main_order(row):
        return next(t for t in row.get("both", row["base"]) if t[0][11:16] >= "06:00")

    result = {}
    for period, _, _, _ in PERIODS:
        a, b = (load(clock, period, "books") for clock in ("raw", "utc"))
        raw, utc = (load(clock, period, "plans") for clock in ("raw", "utc"))
        if raw.keys() != utc.keys():
            return None
        orders = [(main_order(raw[d]), main_order(utc[d])) for d in raw]
        result[period] = dict(changed_side=sum(x[2] != y[2] for x, y in orders),
                              same_instant=sum(utc_stamp(x[0]) == y[0] for x, y in orders))
        for key in a:
            left, right = a[key][-1], b[key][-1]
            if left.keys() != right.keys():
                print("Dates do not match", period, key)
                return
            result[period][key] = paired(left, right)
        left, right = a["base-0-0"][-1], b["base-0-0"][-1]
        result[period]["ex_worst5"] = sum(sorted(right[d]-left[d] for d in left)[5:])
    return write("contrast", result)


if __name__ == "__main__" and run_side(False) and run_side(True):
    print(contrast())
