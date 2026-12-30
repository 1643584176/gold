"""Frozen-plan deadline sensitivity and a separate two-stage timing diagnostic."""
import json
from datetime import timedelta
from statistics import median

from .m1_accounts import INITIAL, TARGET, defensive, limited, reset_if_due
from .m1_clock_replay import PERIODS
from .m1_execution import costlier
from .m1_fixed_clock import read, write
from .m1_idle_swing import prepare
from .m1_lot_size import SizeBook, summary
from .m1_market import FILES, get_day, parse_start


def duration(account):
    start, end = map(parse_start, account[:2])
    return (end.date()-start.date()).days+1


def stage_target(index):
    return TARGET if index % 2 == 0 else INITIAL+500_000


def audit(book, paired=False):
    if (not book.accounts or book.accounts[-1][2] != "pending"
            or sum(book.daily.values()) != sum(r[3] for r in book.accounts)
            or book.worst != max(r[5] for r in book.accounts)
            or book.log is not None and sum(t["pnl"] for t in book.log) != sum(book.daily.values())):
        return None
    times = []
    for i, (row, count) in enumerate(zip(book.accounts, book.counts, strict=True)):
        age = duration(row)
        if book.deadline_days is not None and age > book.deadline_days:
            return None
        if row[2] == "target_reached":
            target = stage_target(i) if paired else TARGET
            if row[3] < target-INITIAL or count < 4:
                return None
            times.append(age)
        elif row[2] == "failed_timeout" and age != book.deadline_days:
            return None
    result = summary(book)
    if paired:
        if result["ended"] != result["passed"] or book.deadline_days is not None:
            return None
        # Neither a completed first stage nor an unfinished second stage counts as a pair.
        result["first"] = (len(times)+1)//2
        result["stage_days"] = times
        result["passed"] = result["ended"] = len(times)//2
        result["pending_stage"] = 1+len(times)%2
        times = [duration((book.accounts[i][0], book.accounts[i+1][1]))
                 for i in range(0, len(times)-1, 2)]
        tail_start = book.accounts[2*result["ended"]][0]
        result["pending_total_days"] = duration((tail_start, book.accounts[-1][1]))
    return dict(result, durations=times, median=median(times) if times else None,
                tail_days=duration(book.accounts[-1]))


def replay(period, start, end, index):
    base = read(f"base_{period}_plans")
    if list(base) != sorted(d for d in index if start <= d < end):
        return None
    books = {}
    for horizon in (14, 90, None, "pair"):
        for offset in range(14):
            for extra in (0, 20, 40):
                book = SizeBook(parse_start(start)+timedelta(days=offset), 20, extra,
                                log=offset == extra == 0)
                book.deadline_days = None if horizon == "pair" else horizon
                books[horizon, offset, extra] = book
    for d, plan in base.items():
        day = get_day(d, index)
        trades = prepare(day, plan)
        if not trades:
            return None
        now = parse_start(d)
        priced = {0: trades}
        for (horizon, _, extra), book in books.items():
            if now.date() < book.start.date():
                continue
            reset_if_due(book, now)
            if horizon == "pair":
                # SizeBook resets the balance, opening days and risk on each pass.
                # The next stage can trade from the next quote day, with no review delay.
                book.target = stage_target(len(book.accounts))
            if extra not in priced:
                priced[extra] = tuple(costlier(t, extra) for t in trades)
            seq = limited(day, priced[extra]) if defensive(book, now) else priced[extra]
            if not book.step(day, now, seq, {}):
                print("Unverified account", d, book.deadline_days, extra)
                return None
    frozen = read(f"base_{period}_books")
    stats, records, logs = {}, {}, {}
    for (horizon, offset, extra), book in books.items():
        book.finish(parse_start(day.last), "pending")
        result = audit(book, horizon == "pair")
        if not result:
            return None
        key = f"{horizon or 'open'}-{offset}-{extra}"
        ledger = [*book.record(), book.peaks, book.daily]
        if horizon == 14:
            original = frozen[f"base-{offset}-{extra}"]
            if json.loads(json.dumps(ledger, default=int)) != original:
                print("Frozen account mismatch", period, key)
                return None
            if book.log is not None and book.log != read(f"base_{period}_trades"):
                return None
        if horizon == "pair" and ledger[0][0] != books[None, offset, extra].accounts[0]:
            return None
        records[key] = ledger
        stats[key] = result
        if book.log is not None:
            logs[key] = book.log
            print(period, key, result, flush=True)
    write(f"deadline_{period}_books", records)
    write(f"deadline_{period}_trades", logs)
    return write(f"deadline_{period}_summary", stats)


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
