"""Independent MACD and platform strategies against regenerated frozen plans."""
from collections import Counter
from datetime import timedelta

from .m1_accounts import defensive, limited, reset_if_due
from .m1_baseline import generate
from .m1_bollinger_replay import CachedBook
from .m1_execution import costlier
from .m1_lot_size import summary
from .m1_macd_platform import FOLLOWUP, FRAMES, MODES, Signals, read_bars
from .m1_market import FILES, ROOT, get_day, parse_start, quote_index, save
from .m1_recent import PERIOD
from .m1_recover31 import paired
from .m1_window_ceiling import opportunity, rolling


PERIODS = (("main", "2019-10-01", "2020-01-01", "2026-12-24"), PERIOD)
EARLY = ("early", "2017-04-01", "2017-07-01", "2020-01-01")


def metrics(book):
    pnl = [t["pnl"] for t in book.log]
    annual = Counter()
    for d, v in book.daily.items():
        annual[d[:4]] += v
    return dict(trades=len(pnl), wins=sum(p > 0 for p in pnl), annual=annual,
                gains=sum(p for p in pnl if p > 0), losses=sum(p for p in pnl if p < 0),
                ex_best5=sum(sorted(book.daily.values())[:-5]))


def replay(period, signals, index, choices=MODES, suffix=""):
    name, warmup, start, end = period
    label = f"macd_{name}_{suffix}"
    days = {}
    for d in sorted(index):
        if warmup <= d < end:
            day = get_day(d, index)
            if day.cutoff:
                days[d] = day
    source = generate(days.values(), start=start)
    if not source or list(source) != [d for d in days if d >= start]:
        return None
    save(label+"plans", source)
    modes = ("base",)+choices
    begin = parse_start(start)
    books = {(m, n, c): CachedBook(begin+timedelta(days=n), 20, c, log=n == c == 0)
             for m in modes for n in range(14) for c in (0, 20, 40)}
    guards, counts = {}, Counter()

    def planner(day, base, _, choices):
        nonlocal guards
        now = parse_start(day.date)
        result = signals.plans(day, counts, choices)
        if result is None:
            return None
        plans, guards = result
        plans["base"], guards["base"] = base, limited(day, base)
        priced, cache = {}, {}
        for (m, n, c), book in books.items():
            if now.date() < book.start.date():
                continue
            reset_if_due(book, now)
            reduced = defensive(book, now) or book.finishing
            key = m, reduced, c
            if key not in priced:
                seq = guards[m] if reduced else plans[m]
                priced[key] = tuple(costlier(t, c) for t in seq) if c else seq
                cache[key] = {}
            if not book.step(day, now, priced[key], cache[key]):
                print("Account mismatch", day.date, key, n)
                return None
        counts["days"] += 1
        if counts["days"] % 300 == 0:
            print(name, day.date, counts, flush=True)
        return plans

    windows = rolling(((days[d], row) for d, row in source.items()), modes=modes,
                      planner=planner, book_factory=lambda now, m: CachedBook(now, 20),
                      regular_plan=lambda *args: guards)
    if not windows:
        return None
    stats, ledger, logs, details = {}, {}, {}, {}
    last = parse_start(days[max(source)].last)
    for (m, n, c), book in books.items():
        book.finish(last, "pending")
        if (sum(book.daily.values()) != sum(r[3] for r in book.accounts)
                or any(r[2] == "target_reached" and (r[3] < 1000000 or count < 4)
                       for r, count in zip(book.accounts, book.counts, strict=True))):
            return None
        key = f"{m}-{n}-{c}"
        ledger[key] = [*book.record(), book.peaks, book.daily]
        stats[key] = dict(summary(book), **paired(books["base", n, c].daily, book.daily))
        if book.log is None:
            continue
        if (sum(t["pnl"] for t in book.log) != sum(book.daily.values())
                or any(a["exit"] >= b["entry"] for a, b in zip(book.log, book.log[1:]))):
            return None
        logs[m] = book.log
        details[m] = dict(metrics(book), windows=opportunity(windows[m])[:3])
        print(name, m, len(book.log), stats[key]["passed"], stats[key]["net"]/100,
              details[m]["annual"], flush=True)
    for suffix, data in (("trades", logs), ("windows", windows), ("books", ledger),
                         ("summary", stats), ("checks", dict(counts=counts, details=details))):
        save(label+suffix, data)
    return True


def run(*, followup_only=False):
    idx = quote_index(FILES, ROOT/"macd_index.json")
    signals = Signals([read_bars(*p) for p in FRAMES])
    if not followup_only and not all(replay(p, signals, idx) for p in PERIODS):
        return False
    return (all(replay(p, signals, idx, FOLLOWUP, "exit_") for p in PERIODS)
            and replay(EARLY, signals, idx, MODES+FOLLOWUP))


if __name__ == "__main__":
    print(run())
