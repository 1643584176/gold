"""Run independent M1 experiments with python -m strategies.m1_directional."""

import csv
from collections import deque
from datetime import datetime, timedelta
from typing import NamedTuple

from .m1_reclaim import ROOT, rows


class Swing:
    def __init__(self, multiplier):
        self.multiplier = multiplier
        self.points = deque(maxlen=4)
        self.rising = True
        self.extreme = None
        self.width = 0.005
        self.trend = 0

    def update(self, price, volatility):
        """Return a confirmed low (+1) or high (-1), using closes only."""
        sign = 1 if self.rising else -1
        if self.extreme is None or sign * (price - self.extreme) > 0:
            self.extreme = price
        elif sign * price <= sign * self.extreme * (1 - sign * self.width):
            self.points.append(self.extreme)
            if len(self.points) == 4:
                a, b, c, d = self.points
                self.trend = 1 if c > a and d > b else -1 if c < a and d < b else 0
            event = (-sign, self.extreme * (1 + sign * self.width / 5))
            self.rising = not self.rising
            self.extreme = price
            self.width = self.threshold(volatility)
            return event
        else:
            return None
        self.width = self.threshold(volatility)

    def threshold(self, volatility):
        return 0.005 if volatility is None else max(0.001, volatility * self.multiplier)

    def reclaimed(self, side, close):
        if len(self.points) < 4:
            return False
        a, b, c, d = self.points
        return side * c < side * a and side * d < side * b < side * close


class SupportBreak:
    """After a lower high, take only the first closing break before the next pivot."""

    def __init__(self):
        self.watch = None

    def update(self, event, points, close, below_mean):
        if event:
            self.watch = None
            if event[0] == -1 and len(points) == 4 and points[-1] < points[-3]:
                self.watch = (points[-2], event[1])
        if self.watch and close < self.watch[0]:
            _, stop = self.watch
            self.watch = None
            if below_mean:
                return (-1, stop)
        return None


class Trade(NamedTuple):
    signal_utc: str
    side: str
    entry_utc: str
    entry: float
    initial_stop: float
    exit_utc: str
    final_stop: float
    exit: float
    pnl_1oz: float
    risk_multiple: float


class Book:
    """One position shared by both directions. No outstanding orders while invested."""

    def __init__(self, only=0, slip=0.05, cover_on_low=False):
        self.only = only
        self.cover_on_low = cover_on_low
        self.cover_pending = False
        self.slip = slip
        self.side = 0
        self.pending = None
        self.trades = []
        self.cash = self.peak = self.dd = 0.0
        self.r_cash = self.r_peak = self.r_dd = 0.0
        self.blocked = 0

    def on_bar(self, stamp, op, high, low, close, spread, event, signal):
        """Compatibility helper for one bar with a spread known at the open."""
        self.on_open(stamp, op, spread)
        self.check_stop(stamp, op, high, low, spread)
        self.on_close(stamp, close, spread, event, signal)

    def on_open(self, stamp, op, spread):
        if self.cover_pending:
            self.finish(stamp, op + spread + self.slip)
            return
        if self.pending:
            when, direction, initial = self.pending
            self.pending = None
            if not self.side and datetime.fromisoformat(stamp) - datetime.fromisoformat(when) == timedelta(minutes=1):
                fill = op + (spread if direction == 1 else 0) + direction * self.slip
                risk = direction * (fill - initial)
                if risk > 0:
                    self.side, self.when, self.opened = direction, when, stamp
                    self.entry, self.risk = fill, risk
                    self.stop = self.initial = initial

    def check_stop(self, stamp, op, high, low, spread):
        if self.side == 1 and low <= self.stop:
            self.finish(stamp, min(op, self.stop) - self.slip)
        elif self.side == -1 and high + spread >= self.stop:
            self.finish(stamp, max(op + spread, self.stop) + self.slip)

    def finish(self, stamp, fill):
        pnl = self.side * (fill - self.entry)
        self.trades.append(Trade(self.when, "long" if self.side == 1 else "short", self.opened,
                                 self.entry, self.initial, stamp, self.stop, fill, pnl, pnl / self.risk))
        self.cash += pnl
        self.r_cash += pnl / self.risk
        self.side = 0
        self.cover_pending = False
        self.mark_equity(0.0)

    def on_close(self, stamp, close, spread, event, signal):
        # A closing signal can only fill at the following minute's open.
        if event:
            side, candidate = event
            if self.cover_on_low and self.side == -1 and side == 1:
                self.cover_pending = True
            if self.side == side:
                self.stop = max(self.stop, candidate) if side == 1 else min(self.stop, candidate)
            if signal and self.only in (0, side):
                if not self.side:
                    self.pending = (stamp, side, candidate)
                elif self.side != side:
                    self.blocked += 1

        mark = close + (spread if self.side == -1 else 0)
        unrealized = self.side * (mark - self.entry) if self.side else 0.0
        self.mark_equity(unrealized)

    def mark_equity(self, unrealized):
        equity = self.cash + unrealized
        r_equity = self.r_cash + (unrealized / self.risk if self.side else 0.0)
        self.peak = max(self.peak, equity)
        self.r_peak = max(self.r_peak, r_equity)
        self.dd = max(self.dd, self.peak - equity)
        self.r_dd = max(self.r_dd, self.r_peak - r_equity)


def choose_filter(books, year):
    """Score only realized shorts in the five prior years. Flat is the zero benchmark."""
    best, score = "skip", 0.0
    for name, book in books.items():
        outcomes = [t.risk_multiple for t in book.trades if t.side == "short"
                    and year - 5 <= int(t.exit_utc[:4]) < year]
        value = sum(min(3.0, r) for r in outcomes)
        if len(outcomes) >= 30 and value > score:
            best, score = name, value
    return best


def run(bars, floor=0.20, slip=0.05):
    # Each book is a separate counterfactual backtest, never a combined portfolio.
    books = {name: Book(direction, slip) for name, direction in
             (("long", 1), ("short", -1), ("both", 0), ("structure", 0))}
    variants = {name: Book(slip=slip, cover_on_low=True)
                for name in ("breakdown", "low_close", "volume", "weak_bounce")}
    forward = Book(slip=slip, cover_on_low=True)
    forward.choices = {}
    active = (*books.values(), *variants.values(), forward)
    volumes = deque()
    volume_sum = 0
    year = None
    support = SupportBreak()
    fast, slow = Swing(20), Swing(60)
    prices, ranges = deque(), deque()
    total = movement = 0.0
    previous = ""
    spread = floor
    for stamp, op, high, low, close, ticks, raw_spread, _ in bars:
        if stamp <= previous:
            print("Timestamp out of order", stamp)
            return None
        previous = stamp
        live = stamp >= "2011"
        if live:
            if stamp[:4] != year:
                year = stamp[:4]
                selected = choose_filter(variants, int(year)) if year >= "2016" else "skip"
                forward.choices[year] = selected
            op = float(op)
            for book in active:
                if book.pending or book.cover_pending:
                    book.on_open(stamp, op, spread)
        high, low = float(high), float(low)
        if live:
            for book in active:
                if book.side:
                    book.check_stop(stamp, op, high, low, spread)
        # Bar summaries become available only after this minute is complete.
        close = float(close)
        ticks = int(ticks)
        strong_volume = len(volumes) == 60 and ticks > 1.5 * volume_sum / 60
        volumes.append(ticks)
        volume_sum += ticks
        if len(volumes) > 60:
            volume_sum -= volumes.popleft()
        next_spread = max(floor, float(raw_spread) * 0.01)
        prices.append(close)
        total += close
        if len(prices) > 28800:
            total -= prices.popleft()
        volatility = movement / 1440 if len(ranges) == 1440 else None
        ranges.append((high - low) / close)
        movement += ranges[-1]
        if len(ranges) > 1440:
            movement -= ranges.popleft()
        slow.update(close, volatility)
        event = fast.update(close, volatility)
        if not live:
            spread = next_spread
            continue
        ma_signal = structure_signal = False
        if event and fast.reclaimed(event[0], close):
            ma_signal = len(prices) == 28800 and event[0] * (close - total / 28800) > 0
            structure_signal = event[0] == slow.trend
        short = support.update(event, fast.points, close, len(prices) == 28800 and close < total / 28800)
        # A low confirmation can trail a long or schedule a short cover, never both.
        low_event = event if event and event[0] == 1 else None
        if short:
            _, prior_high, support_low, lower_high = fast.points
            allowed = {"breakdown": True, "low_close": high > low and close <= low + (high - low) / 4,
                       "volume": strong_volume, "skip": False,
                       "weak_bounce": lower_high - support_low <= (prior_high - support_low) / 2}
        for name, book in variants.items():
            if low_event or short or book.side:
                book.on_close(stamp, close, spread, low_event or short,
                              allowed[name] if short else bool(low_event and ma_signal))
        if low_event or short or forward.side:
            forward.on_close(stamp, close, spread, low_event or short,
                             allowed[selected] if short else bool(low_event and ma_signal))
        for name, book in books.items():
            if event or book.side:
                book.on_close(stamp, close, spread, event,
                              structure_signal if name == "structure" else ma_signal)
        spread = next_spread
    if previous >= "2011":
        books.update(variants)
        books["forward"] = forward
        return books
    print("No evaluation data")


def main():
    books = run(rows())
    if not books:
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "m1_forward_filters.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("signal_year", "short_filter"))
        writer.writerows(books["forward"].choices.items())
    with (folder / "m1_directional_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("mode", "entry_year", "long", "short", "win_pct", "pnl_1oz", "total_R",
                         "full_period_m1_dd", "full_period_m1_dd_R", "blocked_opposite", "open_side"))
        for name, book in books.items():
            with (folder / f"m1_directional_{name}.csv").open("w", encoding="utf-8", newline="") as ledger:
                output = csv.writer(ledger)
                output.writerow(Trade._fields)
                output.writerows(book.trades)
            for year in ["all", *sorted({t.entry_utc[:4] for t in book.trades})]:
                group = [t for t in book.trades if year == "all" or t.entry_utc.startswith(year)]
                longs = sum(t.side == "long" for t in group)
                wins = sum(t.pnl_1oz > 0 for t in group)
                data = [name, year, longs, len(group) - longs, round(100 * wins / len(group), 2) if group else "",
                        round(sum(t.pnl_1oz for t in group), 2), round(sum(t.risk_multiple for t in group), 2)]
                if year == "all":
                    data.extend([round(book.dd, 2), round(book.r_dd, 2), book.blocked, book.side])
                    print(*data)
                writer.writerow(data + [""] * (11 - len(data)))


if __name__ == "__main__":
    main()
