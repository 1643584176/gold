"""Temporary 20 vs 50 oz comparison on identical frozen signals. Money in cents."""
from datetime import timedelta

import numpy as np

from .m1_account_risk import INITIAL, cents
from .m1_accounts import DAILY, FLOOR, TARGET, PathBook, defensive, floor, limited, local, reset_if_due
from .m1_execution import costlier, valid
from .m1_idle_swing import SOURCE, sessions
from .m1_market import ROOT, parse_start, save
from .m1_recover31 import PragueRisk, paired
from .m1_window_ceiling import opportunity, rolling


class LoggedRisk(PragueRisk):
    def add(self, day, r, i, j, *, day_open=None, ounces=20, entry_fee=200):
        if self.audit.log is not None:
            self.audit.log.append(dict(entry=day.q.stamps[i], exit=day.q.stamps[j],
                                       ounces=ounces, side=1 if r["side"] == "long" else -1,
                                       price=cents(r["entry"]), fill=cents(r["exit"]),
                                       stop=cents(r["initial_stop"]) if r["initial_stop"] else None,
                                       pnl=cents(r["balance"])-self.balance, balance=cents(r["balance"])))
        super().add(day, r, i, j, day_open=day_open, ounces=ounces, entry_fee=entry_fee)


def fill(trade, ounces, balance, opening, *, target=TARGET):
    """Recompute affordability and the first target close before applying exit slippage."""
    i, side, entry, stop, end, price, market, marks = trade
    loss = (side*(entry-stop)+10+20)*ounces
    if balance-loss < floor(opening):
        return None
    # Each frozen mark is the close P&L for 20 oz, including the per-ounce fees.
    threshold = ((target-balance)*20+ounces-1)//ounces
    hits = np.flatnonzero(marks >= threshold)
    if hits.size:
        end = i+int(hits[0])+1
        price = int(market[end])
    exit_price = price-side*10
    pnl = (side*(exit_price-entry)-20)*ounces
    return end, exit_price, pnl, bool(hits.size)


class SizeBook(PathBook):
    """Retain the existing 14-day, defensive and minimum-day mechanics at either size."""
    expected = None

    def __init__(self, start, ounces, extra=0, *, log=False):
        super().__init__(start)
        self.ounces = ounces
        self.fee += extra//2
        self.worst = self.gaps = 0
        self.crossings, self.skipped = [], []
        self.log = [] if log else None

    def step(self, day, now, pair, cache):
        if now.date() < self.start.date():
            return True
        reset_if_due(self, now)
        if not isinstance(self.risk, LoggedRisk):
            self.risk = LoggedRisk()
            self.risk.audit = self
            self.risk.date = None
        if self.finishing:
            return super().step(day, now, pair, cache) and self.worst <= DAILY
        risk = self.risk
        opening = risk.balance
        for trade in pair:
            if not valid(trade):
                return False
            i, side, entry, stop = trade[:4]
            result = fill(trade, self.ounces, risk.balance, opening, target=self.target)
            if result is None:
                self.skipped.append(day.q.stamps[i])
                # A blocked regular signal cannot generate its dependent retries.
                if day.times[i] >= 360:
                    break
                continue
            j, price, pnl, triggered = result
            self.opened.add(local(day.q.stamps[i]))
            risk.add(day, dict(side="long" if side > 0 else "short", initial_stop=stop/100,
                               entry=entry/100, exit=price/100, balance=(risk.balance+pnl)/100),
                     i, j, day_open=opening, ounces=self.ounces, entry_fee=10*self.ounces)
            if risk.minimum < FLOOR or risk.daily_loss > DAILY or self.worst > DAILY:
                print("Risk breach", day.q.stamps[j], self.ounces, risk.minimum, self.worst)
                return False
            if triggered or j >= day.cutoff:
                break
        self.daily[day.date] = risk.balance-opening
        if risk.balance >= self.target:
            self.finish(parse_start(day.q.stamps[j]), "target_reached")
        return True


def summary(book):
    done = [r for r in book.accounts if r[2] != "pending"]
    return dict(ended=len(done), passed=sum(r[2] == "target_reached" for r in done),
                losses=sum(r[3] < 0 for r in done), positive_timeouts=sum(
                    r[2] == "failed_timeout" and r[3] > 0 for r in done),
                net=sum(book.daily.values()), tail=book.accounts[-1][3],
                daily=book.worst, drawdown=max(r[4] for r in book.accounts),
                minimum=min(r[6] for r in book.accounts), micro=len(book.micro),
                gaps=book.gaps, crossings=book.crossings, skipped=book.skipped)


def compare(source, start, name):
    begin = parse_start(start)
    books = {(oz, n, c): SizeBook(begin+timedelta(days=n), oz, c, log=n == c == 0)
             for oz in (20, 50) for n in range(14)
             for c in ((0, 20, 40) if oz == 20 else (0, 8, 16, 20, 40))}
    last = None

    def plans(day, base, info, modes):
        nonlocal last
        last = day.last
        now = parse_start(day.date)
        priced = {0: base}
        for (oz, _, cost), book in books.items():
            if now.date() < book.start.date():
                continue
            reset_if_due(book, now)
            if cost not in priced:
                priced[cost] = tuple(costlier(t, cost) for t in base)
            seq = limited(day, priced[cost]) if defensive(book, now) else priced[cost]
            if not book.step(day, now, seq, {}):
                print("Ledger mismatch", day.date, oz, cost)
                return None
        return dict.fromkeys(modes, base)

    windows = rolling(sessions(source), modes=(20, 50), planner=plans, book_factory=SizeBook)
    if not windows or not last:
        return None
    results, summaries, logs = {}, {}, {}
    for (oz, offset, cost), book in books.items():
        book.finish(parse_start(last), "pending")
        if sum(book.daily.values()) != sum(a[3] for a in book.accounts):
            return None
        key = f"{oz}-{offset}-{cost}"
        results[key] = [*book.record(), book.peaks, book.daily]
        summaries[key] = summary(book)
        if book.log is not None:
            logs[oz] = book.log
            print(name, oz, summaries[key], opportunity(windows[oz])[:3], flush=True)
    delta = paired(books[20, 0, 0].daily, books[50, 0, 0].daily)
    save(name+"_books", results)
    save(name+"_windows", windows)
    save(name+"_trades", logs)
    return save(name, dict(results=summaries, delta=delta))


def main():
    for src, start, name in ((SOURCE, "2020-01-01", "lot_size"),
                             (ROOT/"swing_competing_early_plans.json", "2017-01-01", "lot_size_early")):
        if not src.exists() and name == "lot_size_early":
            from .m1_post_stop import earlier
            early = {day.date: plan for day, plan in earlier()}
            if not early:
                return
            save(src.stem, early)
        if not compare(src, start, name):
            print("Replay failed", name)
            return


if __name__ == "__main__":
    main()
