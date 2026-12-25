"""Intraday time to realized profit. Run python -B -m strategies.m1_ftmo_speed."""

import csv
from collections import deque
from datetime import datetime, timedelta
from itertools import takewhile

from .m1_ftmo import INITIAL, PRAGUE
from .m1_ftmo_breakout import market
from .m1_ftmo_intraday import DailySignals, Intraday, audit, beijing_cutoff, covers_cost
from .m1_ftmo_sequence import START, midnight_utc, write
from .m1_ftmo_target import elapsed_minutes
from .m1_reclaim import ROOT, rows


RULES = ("filtered", "expansion", "confirm", "trend", "confirmed_trend", "mixed", "mixed_direct")


class Confirmation:
    def __init__(self):
        self.day = self.watch = None
        self.means = deque(maxlen=30)

    def update(self, now, high, low, close, ticks, side, prior):
        if self.day != now.date():
            self.day = now.date()
            self.watch = None
            self.means.clear()
            self.weight = self.value = 0
        self.weight += ticks
        self.value += ticks * (high + low + close) / 3
        mean = self.value / self.weight if self.weight else None
        trend = 0
        if mean is not None and len(self.means) == 30 and self.means[0] is not None:
            trend = 1 if close > mean > self.means[0] else -1 if close < mean < self.means[0] else 0
        self.means.append(mean)
        confirmed = 0
        if self.watch:
            due, direction, level = self.watch
            if now == due and direction * (close - level) > 0:
                confirmed = direction
            self.watch = None
        if side:
            self.watch = (now + timedelta(minutes=1), side, prior[0 if side > 0 else 1])
        return confirmed, trend


class SpeedPath(Intraday):
    def __init__(self, label, stress, start):
        super().__init__("filtered" if label in ("mixed", "mixed_direct") else label, stress, start)
        self.label = label
        self.extra_source = "trend" if label == "mixed_direct" else "confirmed_trend"

    def advance(self, bar, day, minute, ready, cutoff, extra, trail):
        old = self.accounts[-1] if self.accounts else None
        carry = bool(old and old.book.side and old.day != day)
        self.process(bar, day, minute, ready, cutoff)
        if self.label not in ("mixed", "mixed_direct") or not self.accounts or carry:
            return
        a = self.accounts[-1]
        if a.status != "pending":
            return
        b = a.book
        stamp, close, spread = bar[0], bar[4], bar[6]
        if b.side:
            # The original 180-bar trail can only be looser than the 60-bar trail.
            if a.source == self.extra_source:
                if b.side > 0:
                    b.stop = max(b.stop, trail[1])
                else:
                    b.stop = min(b.stop, trail[0] + spread)
        elif extra and ready and minute < cutoff - 1 and not (b.pending or bar[8] or bar[9]):
            a.decide(stamp, close, spread, None, False, None, extra, trail)
            if b.pending:
                a.source = self.extra_source


def simulate(bars, start=START):
    paths = [SpeedPath(name, stress, start) for stress in (False, True) for name in RULES]
    signals, check = DailySignals(), Confirmation()
    last = ""
    for item in market(bars, with_ticks=True):
        if item is None:
            return None
        bar, ticks = item
        last, op, high, low, close = bar[:5]
        now = datetime.fromisoformat(last).astimezone(PRAGUE)
        day, minute = now.date().isoformat(), now.hour * 60 + now.minute
        cutoff = beijing_cutoff(now)
        liquid = covers_cost(signals.recent / 60, close, bar[6])
        prior = signals.channel.bounds() if signals.day == day and signals.count >= 180 else None
        _, expansion, _, trail = signals.update(day, op, high, low, close)
        ready = signals.count >= 180 and liquid
        confirmed, trend = check.update(now, high, low, close, ticks, expansion if ready else 0, prior)
        if last < paths[0].begin:
            continue
        extra = confirmed if confirmed == trend else 0
        direct = expansion if trend == expansion else 0
        possible = ready and minute < cutoff - 1 and (bar[8] or bar[9] or bar[10] or expansion or confirmed)
        if not possible:
            # Flat accounts with no signal have no change in balance or state.
            for path in paths:
                a = path.accounts[-1] if path.accounts else None
                if (a is None or a.book.side or a.book.pending or a.status == "target_reached"
                        or (path.recent_base is None and last >= path.recent_begin)):
                    current = bar if path.rule == "filtered" else (*bar[:7], None, False, None, 0, trail, 0)
                    path.advance(current, day, minute, False, cutoff, 0, trail)
            continue
        common = (*bar[:7], None, False, None)
        inputs = {"filtered": bar, "mixed": bar, "mixed_direct": bar, "expansion": (*common, expansion, trail, 0),
                  "trend": (*common, direct, trail, 0), "confirm": (*common, confirmed, trail, 0),
                  "confirmed_trend": (*common, extra, trail, 0)}
        for path in paths:
            supplement = direct if path.label == "mixed_direct" else extra
            path.advance(inputs[path.label], day, minute, ready, cutoff, supplement, trail)
    for path in paths:
        if path.accounts and path.accounts[-1].status == "pending":
            path.accounts[-1].end = last
    return [path for path in paths if path.accounts]


def milestones(account):
    """Realized balances only. Never infer a target fill from a candle extreme."""
    first = [None] * 3
    peak = INITIAL
    drawdown = 0
    for trade, balance in zip(account.book.trades, account.settlements, strict=True):
        peak = max(peak, balance)
        drawdown = max(drawdown, peak - balance)
        for i, gain in enumerate((1000, 5000, 10000)):
            if first[i] is None and balance >= INITIAL + gain:
                first[i] = elapsed_minutes(account.begin, trade.exit_utc)
    last = account.settlements[-1] if account.settlements else INITIAL
    return (*first, peak, round(peak - last, 2), round(drawdown, 2))


def main(earlier=False):
    cutoff = midnight_utc(START)
    bars = takewhile(lambda b: b[0] < cutoff, rows()) if earlier else rows()
    warmup = "2010" if earlier else "2019"
    paths = simulate((bar for bar in bars if bar[0] >= warmup), "2011-01-01" if earlier else START)
    if not paths:
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    prefix = "m1_ftmo_speed_earlier" if earlier else "m1_ftmo_speed"
    write(paths, folder, prefix)
    audit(paths, folder, prefix)
    write_milestones(paths, folder, prefix)


def write_milestones(paths, folder, prefix):
    with (folder / f"{prefix}_milestones.csv").open("w", encoding="utf-8", newline="") as file:
        out = csv.writer(file)
        out.writerow(("cost", "rule", "account", "minutes_to_1k", "minutes_to_5k", "minutes_to_10k",
                      "peak_flat_balance", "giveback_usd", "max_closed_drawdown_usd"))
        for path in paths:
            for index, a in enumerate(path.accounts, 1):
                out.writerow(("stress" if path.stress else "normal", path.label, index, *milestones(a)))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--earlier", action="store_true", help="Independently repeat the 2011-2019 sample")
    main(parser.parse_args().earlier)
