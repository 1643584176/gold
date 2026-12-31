"""Serial and rolling 14-day account tests of M1 Bollinger reversals."""
from collections import Counter
from datetime import timedelta
import json
from multiprocessing import Pool

from .m1_account_risk import INITIAL
from .m1_accounts import TARGET, defensive, floor, reset_if_due
from .m1_bollinger import MODES, STOPS, plans
from .m1_clock_replay import PERIODS
from .m1_execution import costlier, net
from .m1_fixed_clock import read, write
from .m1_lot_size import LoggedRisk, SizeBook, summary
from .m1_market import FILES, get_day, parse_start
from .m1_recover31 import paired
from .m1_revisit_review import compare
from .m1_window_ceiling import disjoint, opportunity, rolling


COSTS = (0, 20, 40)


def template(day, now, seq):
    """A day can be translated between opening balances only if no account gate fires."""
    total = high = need = 0
    for tr in seq:
        _, s, entry, stop = tr[:4]
        need = max(need, (s*(entry-stop)+30)*20-total)
        high = max(high, total+int(tr[7].max(initial=0)))
        total += net(tr)
        high = max(high, total)
    if high >= TARGET-INITIAL:
        return None
    trial = SizeBook(now, 20)
    if not trial.step(day, now, seq, {}) or trial.skipped or trial.risk.trades != len(seq):
        return None
    return trial, high, max(need, INITIAL-trial.risk.minimum)


class CachedBook(SizeBook):
    """Reuse marked intraday equity for repeated starts. Always run logged books in full."""

    def step(self, day, now, pair, cache):
        if now.date() < self.start.date():
            return True
        reset_if_due(self, now)
        if self.finishing or self.log is not None:
            return super().step(day, now, pair, cache)
        if not isinstance(self.risk, LoggedRisk):
            self.risk = LoggedRisk()
            self.risk.audit = self
            self.risk.date = None
        if "profile" not in cache:
            cache["profile"] = template(day, now, pair)
        model = cache["profile"]
        r = self.risk
        if (model is None or r.balance+model[1] >= self.target or
                r.balance-model[2] < floor(r.balance)):
            return super().step(day, now, pair, cache)
        trial = model[0]
        v, shift = trial.risk, r.balance-INITIAL
        r.possible_dd = max(r.possible_dd, v.possible_dd, r.possible_peak-(v.minimum+shift))
        r.possible_peak = max(r.possible_peak, v.possible_peak+shift)
        r.daily_loss = max(r.daily_loss, v.daily_loss)
        r.minimum = min(r.minimum, v.minimum+shift)
        r.balance = v.balance+shift
        r.trades += v.trades
        self.daily[day.date] = v.balance-INITIAL
        self.opened.update(trial.opened)
        self.worst = max(self.worst, trial.worst)
        self.gaps += trial.gaps
        self.crossings.extend(trial.crossings)
        return True


def matches_sessions(source, index, start, end):
    """A stray quote during a calendar closure cannot supply a trading session."""
    expected = sorted(d for d in index if start <= d < end)
    omitted = [d for d in expected if d not in source]
    return (list(source) == [d for d in expected if d in source]
            and all(get_day(d, index).cutoff == 0 for d in omitted))


def replay(args, *, study="bollinger", modes=MODES, builder=plans, book_factory=None):
    period, _, start, end, distance = args
    idx = read("quote_index")
    if idx["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    source = read(f"base_{period}_plans")
    if not matches_sessions(source, idx["days"], start, end):
        return None
    name = f"{study}_{period}_{distance}"
    begin = parse_start(start)
    def make(now, mode, cost=0, log=False):
        if book_factory:
            return book_factory(now, mode, cost, log)
        return CachedBook(now, 20, cost, log=log)

    books = {(m, i, c): make(begin+timedelta(days=i), m, c, i == c == 0)
             for m in modes for i in range(14) for c in COSTS}
    last = primary = None
    counts = Counter()

    def planner(day, base, _, modes):
        nonlocal last, primary
        now, last = parse_start(day.date), parse_start(day.last)
        result = builder(day, base, distance)
        if result is None:
            return None
        paths, tags, primary, info, daily_counts = result
        counts.update(daily_counts)
        if "solo" in paths and not paths["solo"]:
            counts["empty"] += 1
        priced, caches = {}, {}
        for (m, offset, cost), book in books.items():
            if now.date() < book.start.date():
                continue
            reset_if_due(book, now)
            reduced = defensive(book, now) or book.finishing
            key = m, reduced, cost
            if key not in priced:
                # A break-even decision can change before costs are applied to fills.
                schedule = primary if reduced else paths
                seq = schedule.get((m, cost), schedule[m])
                priced[key] = tuple(costlier(t, cost) for t in seq) if cost else seq
                caches[key] = {}
            n = len(book.log) if book.log is not None else None
            if not book.step(day, now, priced[key], caches[key]):
                print("Account failure", name, day.date, key, offset, flush=True)
                return None
            if n is None or m == "base":
                continue
            counts[m+"_reduced"] += int(reduced)
            for t in book.log[n:]:
                if t["ounces"] != 20:
                    continue
                if m != "solo" and (reduced or t["entry"] not in tags[m]):
                    continue
                row = info.get(t["entry"])
                if (not row or t["exit"] > row["end"] or
                        t["stop"] != t["price"]-distance*t["side"]):
                    return None
                t.update(event=row["reason"] if t["exit"] == row["end"] else "target",
                         signal=row["signal"], mean20=row["mean20"], last20=row["last20"])
                if "branch" in row:
                    t.update(branch=row["branch"], source=row["source"])
        return paths

    if period == "recent":
        from .m1_recent_quotes import sessions

        cached = sessions()
        if not cached or list(cached) != list(source):
            return None
        records = ((cached[d], row) for d, row in source.items())
    else:
        records = ((get_day(d, idx["days"]), row) for d, row in source.items())
    windows = rolling(records, modes=modes, planner=planner, book_factory=make,
                      regular_plan=lambda day, base, modes, cost: primary)
    if not windows:
        return None
    frozen = read(f"base_{period}_books")
    if (json.loads(json.dumps(windows["base"], default=int)) != read(f"base_{period}_windows")
            or books["base", 0, 0].log != read(f"base_{period}_trades")):
        print("Baseline fills or windows mismatch", name, flush=True)
        return None
    ledgers, stats, logs = {}, {}, {}
    for (m, offset, cost), book in books.items():
        book.finish(last, "pending")
        key = f"{m}-{offset}-{cost}"
        ledgers[key] = [*book.record(), book.peaks, book.daily]
        if m == "base" and json.loads(json.dumps(ledgers[key], default=int)) != frozen[key]:
            print("Frozen ledger mismatch", name, key, flush=True)
            return None
        if (sum(book.daily.values()) != sum(a[3] for a in book.accounts)
                or any(a[2] == "target_reached" and (a[3] < TARGET-INITIAL or n < 4)
                       for a, n in zip(book.accounts, book.counts, strict=True))):
            return None
        stats[key] = dict(summary(book), **paired(books["base", offset, cost].daily, book.daily))
        if book.log is not None:
            if sum(t["pnl"] for t in book.log) != sum(book.daily.values()):
                return None
            logs[m] = book.log
            print(name, m, len(book.log), stats[key]["passed"], stats[key]["net"], flush=True)
    wins = [r for group in windows.values() for r in group if r[2] == "target_reached"]
    checks = dict(counts=counts, joint=len(disjoint(wins)),
                  sensitivity={m: compare(m, stats) for m in modes},
                  windows={m: opportunity(windows[m])[:3] for m in modes})
    for key, value in (("summary", stats), ("books", ledgers), ("windows", windows),
                       ("trades", logs), ("checks", checks)):
        write(f"{name}_{key}", value)
    return name


def run():
    with Pool(6) as pool:
        return pool.map(replay, [(*p, stop) for stop in STOPS for p in PERIODS])


if __name__ == "__main__":
    print(run())
