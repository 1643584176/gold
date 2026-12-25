"""Run python -m strategies.m1_risk_study. One R is one fixed risk unit, no compounding."""

import csv
from collections import deque
from datetime import date

from .m1_directional import Book, SupportBreak, Swing
from .m1_reclaim import ROOT, rows


class PlannedBook(Book):
    """Size at signal close. Never resize with the next open or the realized loss."""

    def __init__(self, short_budget):
        super().__init__(cover_on_low=True)
        self.short_budget = short_budget
        self.results = []
        self.balance = self.high_water = self.max_dd = 0.0
        self.qty = 0.0
        self.short_levels = None

    def plan(self, stamp, close, spread, event, signal):
        super().on_close(stamp, close, spread, event, signal)
        if not self.pending:
            return
        _, side, stop = self.pending
        budget = 1.0 if side == 1 else self.short_budget
        distance = side * (close - stop) + (spread if side == 1 else 0) + 2 * self.slip
        if budget <= 0 or distance <= 0:
            self.pending = None
            return
        self.qty = budget / distance
        self.signal_close = close

    def mark_equity(self, unrealized):
        # The inherited book records unscaled fills. Track signal-sized equity separately.
        value = self.balance + self.qty * unrealized
        self.high_water = max(self.high_water, value)
        self.max_dd = max(self.max_dd, self.high_water - value)

    def finish(self, stamp, fill):
        pnl = self.side * (fill - self.entry) * self.qty
        self.balance += pnl
        nights = (date.fromisoformat(stamp[:10]) - date.fromisoformat(self.opened[:10])).days
        # Post-trade cost scenario only, not broker-specific swaps or a fill model.
        stress = pnl - self.qty * (0.20 + self.entry * nights * 0.05 / 365)
        self.results.append((self.signal_close, self.qty, pnl, stress))
        super().finish(stamp, fill)


def simulate(bars, *, volume_books=None, entry_rules=None):
    """Optional books can delay a volume-filtered short until a later closing signal."""
    books = volume_books
    if books is None:
        books = {name: PlannedBook(budget) for name, budget in
                 (("long", 0), ("breakdown", 1), ("volume", 1), ("volume_half", 0.5))}
    swing, support = Swing(20), SupportBreak()
    prices, ranges, ticks = deque(), deque(), deque()
    total = movement = tick_sum = 0
    spread, previous = 0.20, ""
    for stamp, op, high, low, close, volume, raw_spread, _ in bars:
        if stamp <= previous:
            print("Timestamp out of order", stamp)
            return None
        previous = stamp
        op = float(op)
        for book in books.values():
            if book.pending or book.cover_pending:
                book.on_open(stamp, op, spread)
        high, low = float(high), float(low)
        for book in books.values():
            if book.side:
                book.check_stop(stamp, op, high, low, spread)

        close, volume = float(close), int(volume)
        spread = max(0.20, float(raw_spread) * 0.01)
        volatility = movement / 1440 if len(ranges) == 1440 else None
        event = swing.update(close, volatility)
        ranges.append((high - low) / close)
        movement += ranges[-1]
        if len(ranges) > 1440:
            movement -= ranges.popleft()
        prices.append(close)
        total += close
        if len(prices) > 28800:
            total -= prices.popleft()
        active = len(ticks) == 60 and volume > 1.5 * tick_sum / 60
        ticks.append(volume)
        tick_sum += volume
        if len(ticks) > 60:
            tick_sum -= ticks.popleft()
        if stamp < "2011" or len(prices) < 28800:
            continue
        mean = total / 28800
        short = support.update(event, swing.points, close, close < mean)
        bottom = event if event and event[0] == 1 else None
        buy = bool(bottom and swing.reclaimed(1, close) and close > mean)
        for name, book in books.items():
            candidate = short
            if entry_rules is not None and not book.side:
                rule = entry_rules[name]
                if rule.waiting or short:
                    candidate = rule.update(stamp, high, close, mean, event, short if active else None,
                                            swing.points[-2] if short else None)
            if book.side or bottom or candidate:
                allow = active if volume_books is not None else name == "breakdown" or (name != "long" and active)
                sell = bool(candidate and (entry_rules is not None or allow))
                book.plan(stamp, close, spread, bottom or candidate, buy or sell)
                if sell and book.pending:
                    # Freeze the broken support, signal high and prior range at signal close.
                    book.short_levels = (swing.points[-2], high, close * volatility)
    if previous >= "2011" and len(prices) == 28800:
        return books
    print("Insufficient M1 history")


def main():
    books = simulate(rows())
    if not books:
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "m1_risk_summary.csv").open("w", newline="", encoding="utf-8") as summary, (
        folder / "m1_risk_trades.csv"
    ).open("w", newline="", encoding="utf-8") as ledger:
        stats, trades = csv.writer(summary), csv.writer(ledger)
        stats.writerow(("mode", "exit_year", "trades", "shorts", "net_R", "short_R", "stress_R",
                        "short_stress_R", "full_m1_dd_R", "open_side"))
        trades.writerow(("mode", "signal_utc", "side", "signal_close", "units_per_R", "entry_utc",
                         "entry", "initial_stop", "exit_utc", "exit", "net_R", "stress_R"))
        for mode, book in books.items():
            pairs = list(zip(book.trades, book.results, strict=True))
            for t, (price, qty, pnl, stress) in pairs:
                trades.writerow((mode, t.signal_utc, t.side, price, qty, t.entry_utc, t.entry,
                                 t.initial_stop, t.exit_utc, t.exit, pnl, stress))
            for year in ["all", *sorted({t.exit_utc[:4] for t in book.trades})]:
                group = [r for t, r in pairs if year == "all" or t.exit_utc.startswith(year)]
                shorts = [r for t, r in pairs if t.side == "short" and
                          (year == "all" or t.exit_utc.startswith(year))]
                values = [round(sum(row[i] for row in subset), 4)
                          for i in (2, 3) for subset in (group, shorts)]
                tail = [round(book.max_dd, 4), book.side] if year == "all" else ["", ""]
                stats.writerow([mode, year, len(group), len(shorts), *values, *tail])
                if year == "all":
                    print(mode, len(group), *values, *tail)


if __name__ == "__main__":
    main()
