"""M1 profit target and loss limits only. Entry days are informational."""

import csv
from collections import deque
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from .m1_continuation import Detector
from .m1_directional import Book, SupportBreak
from .m1_reclaim import ROOT, rows


PRAGUE = ZoneInfo("Europe/Prague")
STARTS = ("2011-01-01", "2025-01-01", "2026-01-01", "2026-10-24")
INITIAL, DAILY, FLOOR, TARGET = 100_000, 5_000, 90_000, 110_000
OUNCES = 0.1 * 100


def local_day(stamp):
    return datetime.fromisoformat(stamp).astimezone(PRAGUE).date().isoformat()


class Challenge:
    def __init__(self, mode, start, commission_per_fill=0.0, *, exit_at_target=False, ounces=OUNCES):
        self.mode, self.start = mode, start
        self.begin = datetime.fromisoformat(start).replace(tzinfo=PRAGUE).astimezone(timezone.utc).isoformat()
        self.book = Book(cover_on_low=mode == "volume_half")
        self.commission = commission_per_fill
        self.ounces = ounces
        self.balance = self.equity = self.minimum = self.midnight = INITIAL
        self.day = self.end = self.worst_stamp = ""
        self.max_daily = self.skipped = 0
        self.status = "pending"
        self.open_days = set()
        self.days = {}
        self.settlements = []
        self.gaps = 0
        self.last_quote = None
        self.exit_at_target = exit_at_target
        self.target_pending = False
        self.target_exits = []

    def reset(self, day):
        if self.day != day:
            self.day = day
            self.midnight = self.balance
            self.days[day] = [self.midnight, self.midnight - DAILY, None, "", self.balance]

    def observe(self, stamp, equity):
        self.equity = round(equity, 2)
        self.minimum = min(self.minimum, self.equity)
        row = self.days[self.day]
        row[4] = self.balance
        if row[2] is None or self.equity < row[2]:
            row[2:4] = [self.equity, stamp]
        loss = round(self.midnight - self.equity, 2)
        if loss > self.max_daily:
            self.max_daily, self.worst_stamp = loss, stamp
        if loss > DAILY or self.equity < FLOOR:
            self.status = "failed_daily" if loss > DAILY else "failed_total"
            if loss > DAILY and self.equity < FLOOR:
                self.status = "failed_both"
            self.end = stamp
            return False
        return True

    def settle(self, stamp):
        self.balance = round(self.balance + self.book.trades[-1].pnl_1oz * self.ounces - self.commission, 2)
        self.settlements.append(self.balance)
        if self.observe(stamp, self.balance) and self.balance >= TARGET:
            self.status, self.end = "target_reached", stamp

    def quote(self, stamp, op, high, low, close, spread, *, close_spread=None, force_exit=False):
        """Evaluate openings and existing orders before considering any new closing signal."""
        if self.status != "pending":
            return
        b = self.book
        now = datetime.fromisoformat(stamp)
        if b.side and self.last_quote and (now - self.last_quote).total_seconds() > 60:
            self.gaps += 1
        day = now.astimezone(PRAGUE).date()
        if b.side and self.day and self.day != day.isoformat():
            # Carry the last observable mark across resets, including market closures.
            reset_day = datetime.fromisoformat(self.day).date()
            while reset_day < day:
                reset_day += timedelta(days=1)
                self.reset(reset_day.isoformat())
                midnight = datetime.combine(reset_day, datetime.min.time(), PRAGUE)
                if not self.observe(midnight.astimezone(timezone.utc).isoformat(), self.equity):
                    return
        self.last_quote = now
        self.reset(day.isoformat())
        if force_exit:
            b.pending = None
        if b.pending:
            _, side, stop = b.pending
            entry = op + (spread if side == 1 else 0) + side * b.slip
            projected = self.balance - (side * (entry - stop) + b.slip) * self.ounces - 2 * self.commission
            if projected < max(FLOOR, self.midnight - DAILY):
                self.skipped += 1
                b.pending = None
            else:
                b.on_open(stamp, op, spread)
                if b.side:
                    self.balance = round(self.balance - self.commission, 2)
                    self.open_days.add(self.day)
        if not b.side:
            self.observe(stamp, self.balance)
            return
        d = b.side
        ask = spread if d < 0 else 0
        if not self.observe(stamp, self.balance + d * (op + ask - b.entry) * self.ounces):
            return
        if self.target_pending or force_exit:
            b.finish(stamp, op + ask - d * b.slip)
            if self.target_pending:
                self.target_exits.append(stamp)
            self.target_pending = False
        elif b.cover_pending:
            b.on_open(stamp, op, spread)
        else:
            b.check_stop(stamp, op, high, low, spread)
        if not b.side:
            # Do not count the rest of the bar once the position has exited.
            self.settle(stamp)
            return
        worst = low if d > 0 else high + spread
        if self.observe(stamp, self.balance + d * (worst - b.entry) * self.ounces):
            self.equity = round(self.balance + d * (close + ask - b.entry) * self.ounces, 2)
            if self.exit_at_target:
                # Only the next available open may fill this closing decision.
                closing_spread = spread if close_spread is None else close_spread
                mark = close + (closing_spread if d < 0 else 0)
                net = (d * (mark - b.entry) - b.slip) * self.ounces - self.commission
                self.target_pending = round(self.balance + net, 2) >= TARGET

    def signal(self, stamp, close, spread, pivot, buy, sell):
        if self.status != "pending":
            return
        b = self.book
        if b.side:
            if pivot:
                side, stop = pivot
                if side < 0 and self.mode == "hybrid":
                    stop += spread
                b.on_close(stamp, close, spread, (side, stop), False)
        elif buy and not sell:
            b.on_close(stamp, close, spread, pivot, True)
        elif sell and not buy:
            b.on_close(stamp, close, spread, (-1, sell), True)
        if b.pending:
            _, side, stop = b.pending
            if side * (close - stop) + (spread if side == 1 else 0) + 2 * b.slip <= 0:
                b.pending = None


def simulate(bars, starts=STARTS, commission_per_fill=0.0, *, compare_exits=False):
    exits = (False, True) if compare_exits else (False,)
    accounts = [Challenge(mode, start, commission_per_fill, exit_at_target=early)
                for start in starts for mode in ("hybrid", "volume_half") for early in exits]
    active = []
    waiting = sorted(accounts, key=lambda x: x.begin, reverse=True)
    detector, support = Detector(), SupportBreak()
    prices, ranges, volumes = deque(), deque(), deque()
    total = movement = ticks_sum = 0
    previous, spread = "", 0.20
    for i, (stamp, op, high, low, close, ticks, raw_spread, _) in enumerate(bars):
        if stamp <= previous:
            print("Non-increasing timestamp", stamp)
            return None
        previous = stamp
        while waiting and stamp >= waiting[-1].begin:
            active.append(waiting.pop())
        op, high, low, close, ticks = float(op), float(high), float(low), float(close), int(ticks)
        closing_spread = max(0.20, float(raw_spread) * 0.01)
        for account in active:
            b = account.book
            if b.side or b.pending:
                account.quote(stamp, op, high, low, close, spread, close_spread=closing_spread)
        spread = closing_spread
        pivot, setup = detector.update(i, stamp, close, ticks, movement / 1440 if len(ranges) == 1440 else None)
        ranges.append((high - low) / close)
        movement += ranges[-1]
        if len(ranges) > 1440:
            movement -= ranges.popleft()
        prices.append(close)
        total += close
        if len(prices) > 28800:
            total -= prices.popleft()
        loud = len(volumes) == 60 and ticks > 1.5 * ticks_sum / 60
        volumes.append(ticks)
        ticks_sum += ticks
        if len(volumes) > 60:
            ticks_sum -= volumes.popleft()
        if len(prices) < 28800:
            continue
        mean = total / 28800
        buy = pivot and pivot[0] == 1 and close > mean and detector.swing.reclaimed(1, close)
        broken = support.update(pivot, detector.swing.points, close, close < mean)
        old_short = broken[1] if broken and loud else None
        new_short = setup.stop + spread if setup and setup.side < 0 and all(setup.filters().values()) else None
        if pivot or broken or new_short:
            for account in active:
                if account.mode == "hybrid":
                    account.signal(stamp, close, spread, pivot, buy, new_short)
                else:
                    event = pivot if pivot and pivot[0] == 1 else broken
                    account.signal(stamp, close, spread, event, buy, old_short)
        if active and any(a.status != "pending" for a in active):
            active = [a for a in active if a.status == "pending"]
    for account in active:
        account.end = previous
    return [a for a in accounts if a.end]


def main():
    accounts = simulate(rows())
    if not accounts:
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "m1_ftmo_summary.csv").open("w", encoding="utf-8", newline="") as summary, (
        folder / "m1_ftmo_days.csv"
    ).open("w", encoding="utf-8", newline="") as days:
        stats, detail = csv.writer(summary), csv.writer(days)
        stats.writerow(("start_prague", "strategy", "status", "end_utc", "closed", "entry_days",
                        "balance", "equity", "min_equity", "max_daily_loss", "worst_utc",
                        "risk_skips", "holding_gaps", "open_side"))
        detail.writerow(("start_prague", "strategy", "day_prague", "midnight_balance", "daily_floor",
                         "min_equity", "min_utc", "last_balance"))
        for a in accounts:
            line = (a.start, a.mode, a.status, a.end, len(a.book.trades), len(a.open_days),
                    a.balance, a.equity, a.minimum, a.max_daily, a.worst_stamp, a.skipped, a.gaps, a.book.side)
            stats.writerow(line)
            print(*line)
            for day, values in a.days.items():
                detail.writerow((a.start, a.mode, day, *values))
    with (folder / "m1_ftmo_trades.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("start_prague", "strategy", "signal_utc", "side", "entry_utc", "entry",
                         "initial_stop", "exit_utc", "final_stop", "exit", "net_usd", "balance"))
        for a in accounts:
            previous = INITIAL
            for trade, balance in zip(a.book.trades, a.settlements, strict=True):
                writer.writerow((a.start, a.mode, *trade[:8], round(balance - previous, 2), balance))
                previous = balance


if __name__ == "__main__":
    main()
