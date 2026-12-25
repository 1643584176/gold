"""Short holding-period tests. All entry and take-profit signals use completed M1 bars."""

import argparse
from collections import deque
from datetime import datetime, timedelta

from .m1_compression import Channel
from .m1_ftmo import PRAGUE
from .m1_ftmo_acceleration import frames
from .m1_ftmo_activity import robust_windows
from .m1_ftmo_intraday import Intraday, beijing_cutoff
from .m1_ftmo_sequence import START, midnight_utc
from .m1_ftmo_weekly import Study, reports
from .m1_reclaim import ROOT, rows


MINUTE = timedelta(minutes=1)


class ShortSignals:
    def __init__(self):
        self.last = None

    def update(self, now, op, high, low, close, spread):
        if self.last is None or now.date() != self.last.date() or now - self.last != MINUTE:
            self.count = self.previous = 0
            self.fast = self.slow = close
            self.width = 0.0
            self.widths = deque()
            self.prices = deque(maxlen=3)
            self.levels = Channel(10)
            self.stop = Channel(5)
            self.touch = 0
        self.last = now
        burst = retest = breakout = 0
        if self.count >= 10:
            upper, lower = self.levels.bounds()
            breakout = 1 if close > upper else -1 if close < lower else 0
        mean = self.width / 30
        if self.count >= 30 and mean >= 3 * (spread + 0.10):
            trend = 1 if self.fast > self.slow else -1 if self.fast < self.slow else 0
            if (trend and breakout == trend and breakout != self.previous
                    and trend * (close - self.prices[0]) >= 2 * mean
                    and trend * (close - op) >= 0.5 * (high - low)):
                burst = trend
            if (self.touch == trend and trend and trend * (self.fast - self.slow) >= mean
                    and trend * (close - self.fast) > 0 and trend * (close - op) > 0
                    and (close > self.last_high if trend > 0 else close < self.last_low)):
                retest = trend
        # A valid pullback tested the 9-period EMA, holding the 30-period EMA.
        self.touch = (1 if self.slow < low <= self.fast else
                      -1 if self.fast <= high < self.slow else 0)
        self.last_high, self.last_low = high, low
        self.fast += (close - self.fast) * 2 / 10
        self.slow += (close - self.slow) * 2 / 31
        self.widths.append(high - low)
        self.width += high - low
        if len(self.widths) > 30:
            self.width -= self.widths.popleft()
        self.previous = breakout
        self.prices.append(close)
        self.levels.add(self.count, high, low)
        self.stop.add(self.count, high, low)
        self.count += 1
        return burst, retest, self.stop.bounds()


class ShortPath(Intraday):
    def __init__(self, label, stress, start, limit, mode="scalp"):
        super().__init__(label, stress, start)
        self.mode = mode
        self.limit = timedelta(minutes=limit)
        self.due = None
        self.profit_pending = False

    def process(self, bar, day, minute, ready, cutoff):
        stamp, _, _, _, close, _, spread = bar[:7]
        a = self.accounts[-1] if self.accounts else None
        if (a and a.status == "pending" and a.book.side and not a.target_pending
                and minute < cutoff and day == a.day
                and (self.profit_pending or (self.due and stamp >= self.due))):
            reason = "profit" if self.profit_pending else "time_limit"
            self.planned_exits[stamp] = "weak_close" if self.mode == "weak" else reason
            self.step(bar, force_exit=True)
            self.profit_pending = False
            return
        super().process(bar, day, minute, ready, cutoff)
        a = self.accounts[-1]
        b = a.book
        self.profit_pending = False
        if a.status == "pending" and b.side:
            if b.opened == stamp:
                self.due = None
                if self.mode == "weak":
                    self.review = datetime.fromisoformat(stamp) + self.limit - MINUTE
                else:
                    self.due = (datetime.fromisoformat(stamp) + self.limit).isoformat()
            mark = close if b.side > 0 else close + spread
            gain = b.side * (mark - b.entry)
            if self.mode == "scalp":
                self.profit_pending = gain >= 1.5 * b.risk
            elif self.mode == "weak" and self.review and datetime.fromisoformat(stamp) >= self.review:
                # Review the marked price once, before any exit slippage or commission.
                self.review = None
                if gain <= 0:
                    self.due = stamp


class ShortStudy(Study):
    def __init__(self, name, stress, start, limit, mode="scalp"):
        self.limit, self.mode = limit, mode
        super().__init__(f"{name}_{limit}m", stress, 20, start)

    def new_path(self, start):
        path = ShortPath(self.label, self.stress, start, self.limit, self.mode)
        path.ounces = self.ounces
        return path


def simulate(bars, stress=False, limit=5, start=START):
    studies = [ShortStudy(name, stress, start, limit) for name in ("burst", "retest", "either")]
    begin = midnight_utc(start)
    detector = ShortSignals()
    previous = last_day = ""
    spread = 0.20
    for stamp, op, high, low, close, _, points, _ in bars:
        if stamp <= previous:
            print("Non-increasing timestamp", stamp)
            return None
        previous = stamp
        current_spread = max(0.20, float(points) * 0.01)
        if stamp < begin:
            spread = current_spread
            continue
        now = datetime.fromisoformat(stamp).astimezone(PRAGUE)
        day, minute = now.date().isoformat(), now.hour * 60 + now.minute
        cutoff = beijing_cutoff(now)
        first = day != last_day
        if first:
            for s in studies:
                s.roll(now.date())
            last_day = day
            day_count = 0
        day_count += 1
        op, high, low, close = float(op), float(high), float(low), float(close)
        burst, retest, bounds = detector.update(now, op, high, low, close, current_spread)
        ready = now.weekday() < 5 and day_count >= 180 and minute < cutoff - 1
        if not ready:
            burst = retest = 0
        if first or burst or retest or studies[0].busy or studies[1].busy or studies[2].busy:
            common = (stamp, op, high, low, close, spread, current_spread, None, False, None)
            frame = (common, day, minute, ready, cutoff, {}, {}, bounds, bounds, 0)
            choices = ((burst, "burst"), (retest, "retest"),
                       (burst or retest, "burst" if burst else "retest"))
            for s, (side, source) in zip(studies, choices):
                if first or side or s.busy:
                    s.advance(frame, side, source)
        spread = current_spread
    if not last_day:
        return None
    for s in studies:
        a = s.chain.accounts[-1]
        if a.status == "pending":
            a.end = previous
    return studies


def compare_exits(bars, stress=False, start=START):
    """Keep the weekly rejection baseline intact and change only the exit policy."""
    studies = [Study("with_rejection", stress, 20, start)]
    studies.extend(ShortStudy(f"original_{mode}", stress, start, limit, mode)
                   for limit in (15, 30) for mode in ("cap", "weak"))
    last_day = previous = ""
    for frame in frames(bars, midnight_utc(start)):
        if frame is None:
            return None
        common, day, _, ready, _, sides, sources, _, _, rejection = frame
        previous = common[0]
        first = day != last_day
        if first:
            today = datetime.fromisoformat(day).date()
            for s in studies:
                s.roll(today)
            last_day = day
        side = sides.get("all_signals", 0) if ready else 0
        source = sources.get("all_signals")
        if ready and not side and rejection:
            side, source = rejection, "rejection"
        for s in studies:
            if first or side or s.busy:
                s.advance(frame, side, source)
    if not last_day:
        return None
    for s in studies:
        a = s.chain.accounts[-1]
        if a.status == "pending":
            a.end = previous
    return studies


def main(limit=None, stress=False, compare=False):
    bars = (r for r in rows() if r[0] >= "2019")
    studies = compare_exits(bars, stress) if compare else simulate(bars, stress, limit)
    if studies:
        folder = ROOT / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        group = "base" if compare else f"{limit}m"
        prefix = f"m1_ftmo_scalp_{group}_{'stress' if stress else 'normal'}"
        reports(studies, folder, prefix)
        robust_windows(folder, prefix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    experiment = parser.add_mutually_exclusive_group(required=True)
    experiment.add_argument("--limit", type=int, choices=(5, 15))
    experiment.add_argument("--compare", action="store_true")
    parser.add_argument("--stress", action="store_true")
    main(**vars(parser.parse_args()))
