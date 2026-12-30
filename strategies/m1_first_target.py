"""Overlapping first-account diagnostics. Never pool these starts with serial passes."""
from datetime import timedelta

from .m1_accounts import defensive, limited
from .m1_clock_replay import PERIODS
from .m1_deadline_study import duration
from .m1_execution import costlier
from .m1_fixed_clock import read, write
from .m1_idle_swing import prepare
from .m1_lot_size import SizeBook
from .m1_market import FILES, get_day, parse_start


def horizons(rows, days):
    # Drop partial observation periods symmetrically, even if a target occurred early.
    complete = [r for r in rows if r["available"] >= days]
    return dict(full=len(complete), partial=len(rows)-len(complete),
                reached=sum(0 < r["hit"] <= days for r in complete))


def study(period, index):
    plans = read(f"base_{period}_plans")
    last = parse_start(max(plans))
    active, rows = [], {n: [] for n in (0, 20, 40)}
    month = None
    for d, plan in plans.items():
        day = get_day(d, index)
        base = prepare(day, plan)
        if not base:
            return None
        now = parse_start(d)
        if month != d[:7]:
            month = d[:7]
            for extra in rows:
                book = SizeBook(now, 20, extra)
                book.deadline_days = None
                active.append((book, extra))
        priced = {0: base}
        following = []
        for book, extra in active:
            if now < book.start+timedelta(days=365):
                if extra not in priced:
                    priced[extra] = tuple(costlier(t, extra) for t in base)
                seq = limited(day, priced[extra]) if defensive(book, now) else priced[extra]
                if not book.step(day, now, seq, {}):
                    return None
                if not book.accounts and now < last and (now-book.start).days < 364:
                    following.append((book, extra))
                    continue
            if not book.accounts:
                end = min(last+timedelta(days=1), book.start+timedelta(days=365))
                book.finish(end-timedelta(minutes=1), "pending")
            a, = book.accounts
            if a[3] != sum(book.daily.values()) or (a[2] == "target_reached" and
                                                   (book.counts[0] < 4 or a[3] < 1_000_000)):
                return None
            rows[extra].append(dict(start=a[0][:10], available=(last-parse_start(a[0])).days+1,
                                    hit=duration(a) if a[2] == "target_reached" else 0,
                                    account=a, days=book.counts[0], gaps=book.gaps,
                                    daily=book.worst, blocked=len(book.skipped)))
        active = following
    results = {}
    for extra, sample in rows.items():
        sample.sort(key=lambda r: r["start"])
        if len(sample) != len({d[:7] for d in plans}) or active:
            return None
        counts = {h: horizons(sample, h) for h in (14, 90, 365)}
        print(period, extra, counts, flush=True)
        results[extra] = dict(rows=sample, horizons=counts)
    return write(f"first_target_{period}", results)


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for period, _, _, _ in PERIODS:
        if not study(period, index["days"]):
            return None
    return True


if __name__ == "__main__":
    print(run())
