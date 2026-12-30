"""Measure independent 14-day opportunities on completed project quote sessions.

Every quote day starts a separate simulated account. These overlapping accounts
cannot be added together. Selecting the earliest finish below is hindsight only.
"""
from datetime import timedelta

from .m1_accounts import PathBook, defensive, limited
from .m1_execution import costlier
from .m1_idle_swing import SOURCE, prepare, sessions
from .m1_market import parse_start, save
from .m1_reversal_response import alternatives


def rolling(records=None, modes=("base", "stop_bounce"), planner=alternatives, *, cost=0,
            book_factory=None, own_signals=False, regular_plan=None):
    """A regular_plan callback can supply the sole defensive/micro signal or an empty day."""
    active = []
    results = {mode: [] for mode in modes}
    last = None
    for day, row in sessions() if records is None else records:
        now = parse_start(day.date)
        if last is not None and now <= last:
            return None
        last = now
        base = prepare(day, row)
        if not base:
            return None
        plans = planner(day, base, {}, modes)
        if not plans:
            return None
        if cost:
            plans = {m: tuple(costlier(t, cost) for t in plans.get((m, cost), plans[m]))
                     for m in modes}
            base = tuple(costlier(t, cost) for t in base)
        if regular_plan is None:
            defaults = {m: plans[m] if own_signals else base for m in modes}
            guards = {m: limited(day, seq) for m, seq in defaults.items()}
        else:
            defaults = guards = regular_plan(day, base, modes, cost)
        for mode in modes:
            account = PathBook(now) if book_factory is None else book_factory(now, mode)
            account.fee += cost//2
            active.append((now, mode, account))
        cache, remaining = {}, []
        for start, mode, book in active:
            due = start+timedelta(days=14)
            if now >= due:
                book.finish(due-timedelta(minutes=1), "failed_timeout")
            else:
                seq = guards[mode] if defensive(book, now) else defaults[mode] if book.finishing else plans[mode]
                key = tuple(id(t) for t in seq)
                if not book.step(day, now, seq, cache.setdefault(key, {})):
                    return None
            if book.accounts:
                results[mode].append(book.accounts[0])
            else:
                remaining.append((start, mode, book))
        active = remaining
    if last is None:
        return None
    # Day 14 counts only after its last permitted trading minute.
    horizon = last+timedelta(days=1)
    for start, mode, book in active:
        due = start+timedelta(days=14)
        if due <= horizon:
            book.finish(due-timedelta(minutes=1), "failed_timeout")
            results[mode].append(book.accounts[0])
    # Apply the same right censoring to winners and timeouts.
    return {m: sorted(r for r in rows if parse_start(r[0])+timedelta(days=14) <= horizon)
            for m, rows in results.items()}


def disjoint(rows):
    """Maximum count of non-overlapping intervals, with the exit day occupied."""
    picked = []
    for row in sorted(rows, key=lambda r: r[1]):
        if not picked or row[0][:10] > picked[-1][1][:10]:
            picked.append(row)
    return picked


def opportunity(rows):
    wins = [r for r in rows if r[2] == "target_reached"]
    count = len(disjoint(wins))
    next_best = None
    for row in sorted(rows, key=lambda r: -r[3]):
        if row[2] != "failed_timeout":
            continue
        compatible = [w for w in wins if w[1][:10] < row[0][:10] or w[0][:10] > row[1][:10]]
        if len(disjoint(compatible)) == count:
            next_best = row
            break
    return len(rows), len(wins), count, next_best


if __name__ == "__main__":
    windows = rolling()
    if windows:
        save("window_ceiling_"+SOURCE.stem, windows)
        for key, rows in windows.items():
            total, wins, independent, closest = opportunity(rows)
            print(key, "windows", total, "passes", wins, "non-overlapping", independent)
            if closest:
                print("Closest compatible timeout", closest[0][:10], closest[3]/100)
