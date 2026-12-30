"""Serial 14-day challenges, Prague opening days and early completion orders."""
from copy import copy
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from .m1_account_risk import INITIAL, Risk
from .m1_market import parse_start


PRAGUE = ZoneInfo("Europe/Prague")
DAILY = 500_000
FLOOR = INITIAL-1_000_000
TARGET = INITIAL+1_000_000


def local(stamp):
    return datetime.fromisoformat(stamp).astimezone(PRAGUE).date().isoformat()


def floor(opening):
    return max(opening-DAILY, FLOOR)


def deadline(book):
    """Only the separate deadline sensitivity replay overrides the 14-day clock."""
    days = getattr(book, "deadline_days", 14)
    if days is None:
        return datetime.max.replace(tzinfo=book.start.tzinfo)
    return book.start.replace(hour=0, minute=0)+timedelta(days=days)


class Trace:
    def __init__(self, account):
        self.account = account
        self.balance = self.opening = self.peak = self.minimum = INITIAL
        self.peak_at = account[0]
        self.date = None
        self.drop = self.day_loss = self.count = 0
        self.days = set()
        self.gaps = []
        self.worst = self.drawdown = self.bottom = None

    def mark(self, stamp, top, low, settled=None):
        day = local(stamp)
        if day != self.date:
            self.date, self.opening = day, self.balance
        if top > self.peak:
            self.peak, self.peak_at = top, stamp
        if self.peak-low > self.drop:
            self.drop = self.peak-low
            self.drawdown = (self.peak_at, self.peak, stamp, low, self.opening)
        if low < self.minimum:
            self.minimum, self.bottom = low, stamp
        if self.opening-low > self.day_loss:
            self.day_loss = self.opening-low
            self.worst = (stamp, self.opening, low, floor(self.opening))
        if settled is not None:
            self.balance = settled
        return low >= floor(self.opening)

    def add(self, day, indices, fill):
        start, end = fill["entry"], fill["exit"]
        i, j = indices[start], indices[end]
        self.days.add(local(start))
        self.count += 1
        q = day.q
        d, entry, stop = fill["side"], fill["price"], fill["stop"]
        if not self.account[0] <= start <= end <= self.account[1] or i < 1:
            return False
        if self.balance+fill["pnl"] != fill["balance"]:
            return False
        ounces = fill.get("ounces", 20)
        if (d*(fill["fill"]-entry)-20)*ounces != fill["pnl"]:
            return False
        gaps = np.flatnonzero(np.diff(day.times[i:j+1]) != 1)
        for n in gaps:
            self.gaps.append((q.stamps[i+n], q.stamps[i+n+1]))
        spread = q.spread[i-1:j] if d < 0 else 0
        def equity(arr):
            return self.balance+(d*(arr[i:j+1]+spread-entry)-10)*ounces
        top = equity(q.high if d > 0 else q.low)
        low = equity(q.low if d > 0 else q.high)
        at_open = int(equity(q.op)[-1])
        paid = int(fill["balance"])
        price = int(q.op[j])+(int(q.spread[j-1]) if d < 0 else 0)
        possible_stop = stop is not None and d*(price-stop) > 0 and fill["fill"] == stop-d*10
        top[-1] = max(at_open, paid, int(top[-1]) if possible_stop else at_open)
        low[-1] = min(at_open, paid)
        for n, (high, bottom) in enumerate(zip(top.tolist(), low.tolist()), i):
            if not self.mark(q.stamps[n], high, bottom, paid if n == j else None):
                print("Below equity floor", q.stamps[n], self.opening, bottom)
                return False
        return True

    def result(self):
        a = self.account
        if (self.balance-INITIAL, self.drop, self.minimum, self.count) != (a[3], a[4], a[6], a[7]):
            print("Mismatch", a, self.balance, self.drop, self.minimum, self.count)
            return None
        return dict(start=a[0], end=a[1], status=a[2], days=sorted(self.days),
                    balance=self.balance, dd=self.drop, drawdown=self.drawdown,
                    daily=self.day_loss, utc_daily=a[5], worst=self.worst,
                    minimum=self.minimum, bottom=self.bottom, gaps=self.gaps, trades=self.count)


def apply(day, trade, risk, opening):
    k, d, entry, stop, j, price, market, marks = trade
    if (d*(int(market[k])-stop) <= 0 or
            risk.balance-(d*(entry-stop)+10)*20-400 < max(INITIAL-1000000, opening-500000)):
        return None
    triggers = np.flatnonzero(marks >= INITIAL+1000000-risk.balance)
    if triggers.size:
        j = k+int(triggers[0])+1
        price = int(market[j])
    exit_price = price-d*10
    settled = risk.balance+d*(exit_price-entry)*20-400
    risk.add(day, dict(side="long" if d > 0 else "short", initial_stop=stop/100, entry=entry/100,
                       exit=exit_price/100, balance=settled/100), k, j, day_open=opening)
    if risk.minimum < INITIAL-1000000 or risk.daily_loss > 500000:
        return None
    return j, not triggers.size and j < day.cutoff


class Chain:
    def __init__(self, start):
        self.start = start
        self.risk = Risk()
        self.accounts = []
        self.daily = {}

    def finish(self, stamp, status):
        v = self.risk
        self.accounts.append((self.start.isoformat(), stamp.isoformat(), status, v.balance-INITIAL,
                              v.possible_dd, v.daily_loss, v.minimum, v.trades))
        self.risk = Risk()
        self.start = stamp+timedelta(minutes=1)

    def step(self, day, now, pair, cache):
        if self.start.date() > now.date():
            return True
        due = deadline(self)
        if now >= due:
            self.finish(due-timedelta(minutes=1), "failed_timeout")
        v = self.risk
        opening = v.balance
        key = (pair[0][0], pair[0][1], *vars(v).values())
        if key not in cache:
            for trade in pair:
                if trade is None:
                    break
                result = apply(day, trade, v, opening)
                if result is None:
                    return False
                j, stopped = result
                if not stopped:
                    break
            cache[key] = copy(v), j
        else:
            snapshot, j = cache[key]
            self.risk = v = copy(snapshot)
        self.daily[day.date] = v.balance-opening
        if v.balance >= INITIAL+1000000:
            self.finish(parse_start(day.q.stamps[j]), "target_reached")
        return True


class MinimumDays(Chain):
    """Keep the project's UTC deadline and vary only eligibility for a new account.

    A target exit still flattens the position. Until the fourth opening day,
    the same account continues with the next session's unmodified 0.2-lot plan.
    """
    def __init__(self, start, required=4):
        super().__init__(start)
        self.required = required
        self.opened = set()
        self.counts = []
        self.early = []

    def record(self):
        return [self.accounts, self.counts, self.early]

    def step(self, day, now, pair, cache):
        if self.start.date() > now.date():
            return True
        due = deadline(self)
        if now >= due:
            self.finish(due-timedelta(minutes=1), "failed_timeout")
        # In this intraday model all entries of a session share the same local date.
        dates = {local(day.q.stamps[t[0]]) for t in pair if t is not None}
        if len(dates) != 1:
            return False
        self.opened.update(dates)
        return super().step(day, now, pair, cache)

    def finish(self, stamp, status):
        if status == "target_reached" and len(self.opened) < self.required:
            self.early.append((self.start.isoformat(), stamp.isoformat(),
                               len(self.opened), self.risk.balance))
            return
        self.counts.append(len(self.opened))
        self.opened.clear()
        super().finish(stamp, status)


def timed_fill(day, k, side, fee=10):
    """Time exit only. Quote holes delay execution, never skip a losing order."""
    q, t = day.q, day.times
    if not 0 < k < day.cutoff < len(t) or side not in (-1, 1):
        return None
    j = min(int(t.searchsorted(int(t[k])+2)), day.cutoff)
    entry = int(q.op[k])+(int(q.spread[k-1]) if side > 0 else 0)+side*10
    exit_price = int(q.op[j])+(int(q.spread[j-1]) if side < 0 else 0)-side*10
    return dict(entry=q.stamps[k], exit=q.stamps[j], side=side, lots=0.01, ounces=1,
                price=entry, fill=exit_price, minutes=int(t[j]-t[k]), exit_index=j,
                commission=2*fee, pnl=side*(exit_price-entry)-2*fee)


class MicroDays(MinimumDays):
    target = TARGET

    def __init__(self, start, required=4, fee=10):
        super().__init__(start, required)
        self.fee = fee
        self.micro = []
        self.finishing = False

    def record(self):
        return [*super().record(), self.micro]

    def finish(self, stamp, status):
        self.finishing = status == "target_reached" and len(self.opened) < self.required
        super().finish(stamp, status)

    def step(self, day, now, pair, cache):
        due = deadline(self)
        if not self.finishing or now >= due:
            return super().step(day, now, pair, cache)
        # Optional early orders do not satisfy the regular-signal rule for a micro day.
        first = next((t for t in pair if t is not None and day.times[t[0]] >= 360), None)
        if first is None:
            self.daily.setdefault(day.date, 0)
            return True
        k, side = first[:2]
        date = local(day.q.stamps[k])
        if date in self.opened:
            return True
        fill = timed_fill(day, k, side, self.fee)
        if fill is None or local(fill["exit"]) != date:
            return False
        opening = self.risk.balance
        settled = opening+fill["pnl"]
        self.risk.add(day, dict(side="long" if side > 0 else "short", initial_stop=None,
                                entry=fill["price"]/100, exit=fill["fill"]/100, balance=settled/100),
                      k, fill["exit_index"], day_open=opening, ounces=1, entry_fee=self.fee)
        if self.risk.minimum < FLOOR or self.risk.daily_loss > DAILY:
            print("Risk limit crossed", day.date)
            return False
        self.opened.add(date)
        self.daily[day.date] = fill["pnl"]
        self.micro.append(dict(fill, account=self.start.isoformat(), opening=opening,
                               balance=settled, days=len(self.opened)))
        if len(self.opened) >= self.required:
            self.finishing = False
            if settled >= self.target:
                self.finish(parse_start(fill["exit"]), "target_reached")
            # Below target after the fourth day: normal signals resume next session.
        return True


class PathBook(MicroDays):
    def __init__(self, start):
        super().__init__(start)
        self.peaks = []

    def finish(self, stamp, status):
        if status != "target_reached" or len(self.opened) >= self.required:
            self.peaks.append(self.risk.possible_peak-INITIAL)
        super().finish(stamp, status)


def limited(day, trades):
    """Keep only the first regular trade. The early and repeat trades are optional."""
    off = int(day.times[trades[0][0]] < 360)
    return (trades[off],)


def defensive(book, now, loss=2000):
    due = deadline(book)
    return bool(loss and now < due and not book.finishing and book.risk.balance <= INITIAL-100*loss)


def reset_if_due(book, now):
    due = deadline(book)
    if now >= due:
        book.finish(due-timedelta(minutes=1), "failed_timeout")
