"""Hindsight only: can any choice of hold or first large-pullback exit add passes?"""
from bisect import bisect_left
from copy import deepcopy
from datetime import timedelta
from functools import lru_cache

from .m1_accounts import TARGET, defensive, limited, reset_if_due
from .m1_clock_replay import PERIODS
from .m1_fixed_clock import load, read, write
from .m1_idle_swing import prepare
from .m1_lot_size import SizeBook
from .m1_market import parse_start
from .m1_return_path import replace
from .m1_window_ceiling import disjoint


def options(day, book, now, base, flat):
    if defensive(book, now):
        return (limited(day, base),)
    if book.finishing or flat is base:
        return (base,)
    return base, flat


def paths(records, start, first, bounds=None):
    """One account. Retain each distinct pass day and a timeout if reachable."""
    due = start+timedelta(days=14)
    active = [(SizeBook(start, 20), ())]
    ends, fallback = {}, None
    for i in range(first, len(records)):
        day, now, base, flat = records[i]
        if now >= due or not active:
            break
        following = []
        for book, exits in active:
            if bounds and book.risk.balance+bounds[i] < TARGET:
                # The whole subtree can at best time out. Keep one actual witness.
                if fallback is None or len(exits) < len(fallback[1]):
                    fallback = book, exits, i
                continue
            choices = options(day, book, now, base, flat)
            for n, seq in enumerate(choices):
                # Only fork before a decision. Target, micro and defense stay in SizeBook.
                branch = book if n == len(choices)-1 else deepcopy(book)
                changed = exits+(day.date,) if n else exits
                if not branch.step(day, now, seq, {}):
                    return None
                if not branch.accounts:
                    following.append((branch, changed))
                elif i not in ends or len(changed) < len(ends[i][1]):
                    ends[i] = branch.accounts[0], changed
        active = following
    if fallback is not None:
        book, exits, left = fallback
        for i in range(left, len(records)):
            day, now, base, flat = records[i]
            if now >= due:
                break
            seq = options(day, book, now, base, flat)[0]
            if not book.step(day, now, seq, {}) or book.accounts:
                return None
        active.append((book, exits))
    if active:
        book, exits = min(active, key=lambda item: len(item[1]))
        if due <= records[-1][1]:
            book.finish(due-timedelta(minutes=1), "failed_timeout")
        else:
            book.finish(parse_start(records[-1][0].last), "pending")
        ends[None] = book.accounts[0], exits
    return list(ends.values())


def verify(records, start, decisions):
    book = SizeBook(start, 20)
    selected = set(decisions)
    for day, now, base, flat in records:
        if now < start:
            continue
        reset_if_due(book, now)
        choices = options(day, book, now, base, flat)
        if day.date in selected and len(choices) < 2:
            return None
        if not book.step(day, now, choices[int(day.date in selected)], {}):
            return None
    book.finish(parse_start(records[-1][0].last), "pending")
    return book.accounts


def ceiling(records, begin, *, potential=None):
    times = [rec[1] for rec in records]
    horizon = times[-1]+timedelta(days=1)

    @lru_cache(None)
    def solve(start, after_pass=False):
        # A pass uses up its quote day. A timeout leaves the reset day available.
        first = bisect_left(times, start+timedelta(days=int(after_pass)))
        if first == len(times):
            return 0, (), None
        bounds = None
        if potential is not None:
            end = bisect_left(times, start+timedelta(days=14))
            bounds = {end: 0}
            for i in range(end-1, first-1, -1):
                bank, mark = potential[i]
                bounds[i] = max(mark, bank+bounds[i+1])
        edges = paths(records, start, first, bounds)
        if not edges:
            return None
        best, earliest = None, None
        for account, exits in edges:
            win = account[2] == "target_reached"
            if win and earliest is None:
                earliest = account
            if account[2] == "pending":
                rest = 0, (), None
            else:
                reset = parse_start(account[1][:10]) if win else start+timedelta(days=14)
                rest = solve(reset, win)
            if rest is None:
                return None
            path = int(win)+rest[0], exits+rest[1]
            if best is None or (path[0], -len(path[1])) > (best[0], -len(best[1])):
                best = path
        return (*best, earliest)

    accounts = []
    for n in range(14):
        start = begin+timedelta(days=n)
        optimum = solve(start)
        if optimum is None:
            return None
        count, exits, _ = optimum
        realized = verify(records, start, exits)
        if not realized or count != sum(r[2] == "target_reached" for r in realized):
            return None
        accounts.append(dict(passed=count, exits=exits, accounts=realized))
    wins, total = [], 0
    for start in times:
        if start+timedelta(days=14) > horizon:
            break
        outcome = solve(start)
        if outcome is None:
            return None
        total += 1
        if outcome[2]:
            wins.append(outcome[2])
    solve.cache_clear()
    return dict(offsets=accounts, windows=[total, len(wins), len(disjoint(wins))], wins=wins)


def run():
    index = read("quote_index")["days"]
    for period, _, start, end in PERIODS:
        plans = read("base_"+period+"_plans")
        events = read("distance_"+period+"_events")["rows"]
        records = []
        for d, day in load(index, start, end).items():
            base = prepare(day, plans[d])
            flat = replace(day, base, events.get(d), "distance")
            records.append((day, parse_start(d), base, flat))
        result = ceiling(records, parse_start(start))
        if not result:
            print("Unverified", period)
            return
        print(period, result["windows"], [r["passed"] for r in result["offsets"]],
              result["offsets"][0]["exits"], flush=True)
        write("return_ceiling_"+period, result)
        del records


if __name__ == "__main__":
    run()
