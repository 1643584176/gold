"""Rebuild a fixed candidate from raw M1, with no cached account profiles or observed exits."""
import csv
import json
from copy import copy
from datetime import timedelta

from .m1_accounts import defensive, limited, reset_if_due
from .m1_baseline import generate
from .m1_execution import costlier, cut
from .m1_fixed_clock import OUTPUT, read, write
from .m1_idle_swing import prepare
from .m1_live_structure import stream
from .m1_lot_size import SizeBook, summary
from .m1_market import FILES, get_day, parse_start, prefix
from .m1_recent import PERIOD
from .m1_two_directions import Major, direction, step


CHOICE = "breach_paper"
SOURCE = "pivot_race_recent_0_"
STEM = "profit_verified_recent"


def close_index(day, big, small, k, side, end):
    """Arm once. The earlier small or major invalidation decides whether to leave."""
    clock = day.times
    if (clock[k]-clock[k-1] == 1 and direction(big[k-1]) == side
            and direction(small[k-1]) == -side):
        anchor = k-1
    else:
        anchor = None
        for j in range(k, end):
            if (direction(small[j]) == -side and small[j][3] == j
                    and clock[j+1]-clock[j] == 1):
                if direction(big[j]) == side:
                    anchor = j
                break
    if anchor is None:
        return None
    floor, cancel = side*big[anchor][1], side*small[anchor][1]
    for j in range(anchor+1, end):
        if clock[j]-clock[j-1] != 1:
            break
        close = side*int(day.q.close[j])
        if close <= floor:
            if j+1 < day.cutoff and clock[j+1]-clock[j] == 1:
                return j+1
            break
        if close >= cancel:
            break
    return None


def adjust(day, big_state, base):
    pos = int(day.times[base[0][0]] < 360)
    start = base[pos][0]-1
    old = copy(big_state)
    big = big_state.scan(day)
    small = stream(day, start, step(day, start))
    for idx in range(pos, len(base)):
        tr = base[idx]
        k, side, _, _, end = tr[:5]
        i = close_index(day, big, small, k, side, end)
        if i is None:
            continue
        view = prefix(day, i)
        partial = stream(view, start, step(view, start))
        if close_index(view, old.scan(view), partial, k, side, i) != i:
            return None
        # Keep watching the frozen stop on paper. A later retry is not moved forward.
        return base[:idx]+(cut(tr, i),)+base[idx+1:]
    return base


def export(book):
    fields = ("entry", "exit", "side", "ounces", "price", "fill", "stop", "pnl", "balance")
    with (OUTPUT/(STEM+"_trades.csv")).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["account", "entry_utc", "exit_utc", "side", "ounces", "entry_usd",
                         "exit_usd", "stop_usd", "net_usd", "balance_usd"])
        index = 0
        for n, account in enumerate(book.accounts, 1):
            for t in book.log[index:index+account[7]]:
                writer.writerow([n, t["entry"], t["exit"], "buy" if t["side"] == 1 else "sell",
                                 t["ounces"], *["" if t[k] is None else f"{t[k]/100:.2f}"
                                                 for k in fields[4:]]])
            index += account[7]
    with (OUTPUT/(STEM+"_accounts.csv")).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["account", "start_utc", "end_utc", "status", "net_usd", "drawdown_usd",
                         "daily_loss_usd", "min_equity_usd", "trades", "opening_days_prague"])
        for n, (a, count) in enumerate(zip(book.accounts, book.counts, strict=True), 1):
            writer.writerow([n, *a[:3], *[f"{p/100:.2f}" for p in a[3:7]], a[7], count])


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    _, warm, start, end = PERIOD
    days = {}
    for d in sorted(index["days"]):
        if warm <= d < end:
            day = get_day(d, index["days"])
            if day.cutoff > 0:
                days[d] = day
    if any(day.cutoff >= len(day.times) for day in days.values()):
        return None
    plans = generate(days.values(), start=start)
    if not plans or json.loads(json.dumps(plans, default=int)) != read("base_recent_plans"):
        return None
    print("Verified source sessions", len(plans), flush=True)
    major = Major()
    books = {(m, i, c): SizeBook(parse_start(start)+timedelta(days=i), 20, c, log=i == c == 0)
             for i in range(14) for c in (0, 20, 40) for m in ("base", CHOICE)}
    last = None
    for d, day in days.items():
        if d < start:
            major.scan(day)
            continue
        base = prepare(day, plans[d])
        if not base:
            return None
        changed = adjust(day, major, base)
        if not changed or any(a[4] >= b[0] for a, b in zip(changed, changed[1:])):
            return None
        now, last = parse_start(d), parse_start(day.last)
        guard = limited(day, base)
        for (m, i, cost), book in books.items():
            if now.date() < book.start.date():
                continue
            reset_if_due(book, now)
            seq = guard if defensive(book, now) or book.finishing else (base if m == "base" else changed)
            actual = tuple(costlier(tr, cost) for tr in seq) if cost else seq
            if not book.step(day, now, actual, {}):
                return None
    frozen, logs = read(SOURCE+"books"), read(SOURCE+"trades")
    reference = read(SOURCE+"summary")
    results = {}
    for (m, i, cost), book in books.items():
        book.finish(last, "pending")
        k = f"{m}-{i}-{cost}"
        ledger = [*book.record(), book.peaks, book.daily]
        stats = summary(book)
        if (json.loads(json.dumps(ledger, default=int)) != frozen[k]
                or any(v != reference[k][key] for key, v in json.loads(json.dumps(stats, default=int)).items())
                or (book.log is not None and book.log != logs[m])):
            print("Unmatched ledger", k)
            return None
        profits = sorted(book.daily.values(), reverse=True)
        results[k] = dict(stats, without5=stats["net"]-sum(profits[:5]),
                          without20=stats["net"]-sum(profits[:20]))
    print("Verified full ledgers", len(results))
    export(books[CHOICE, 0, 0])
    return write(STEM, dict(period=PERIOD, choice=CHOICE, checks=results))


if __name__ == "__main__":
    print(run())
