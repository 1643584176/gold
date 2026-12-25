"""M1 signal-time lot selection on fresh 7/14-day starts and a continuous chain."""

import argparse
from collections import deque
from datetime import date, datetime

from .m1_ftmo_acceleration import MINUTE, frames
from .m1_ftmo_sequence import START, midnight_utc
from .m1_ftmo_weekly import Study, reports
from .m1_reclaim import ROOT, rows


BASE = ("with_rejection", "direction", "range")
EXTRA = ("pullback_fixed", "pullback_direction", "pullback_range")


class Strength:
    def __init__(self):
        self.last = None
        self.closes = deque(maxlen=30)
        self.widths = deque(maxlen=60)
        self.changes = deque(maxlen=30)
        self.width = self.distance = 0.0
        self.previous_break = 0

    def update(self, frame):
        common, day, _, ready, _, _, _, _, tight, _ = frame
        stamp, _, high, low, close, _, spread = common[:7]
        now = datetime.fromisoformat(stamp)
        if self.last is None or self.day != day or now - self.last != MINUTE:
            self.closes.clear()
            self.widths.clear()
            self.changes.clear()
            self.width = self.distance = 0.0
            self.previous_break = 0
        self.last, self.day = now, day
        if self.closes:
            if len(self.changes) == 30:
                self.distance -= self.changes[0]
            change = abs(close - self.closes[-1])
            self.changes.append(change)
            self.distance += change
        direction = pullback = breakout = 0
        wide = False
        if len(self.closes) == 30:
            top, bottom = self.prior
            breakout = 1 if close > top else -1 if close < bottom else 0
            move = close - self.closes[0]
            if move and round(3 * abs(move) - self.distance, 8) >= 0:
                direction = 1 if move > 0 else -1
            if ready and len(self.widths) == 60:
                mean = self.width / 60
                cost = spread + 0.10
                wide = round(mean - 8 * cost, 8) >= 0
                # Five bars immediately before the signal must have moved against the trend.
                if (breakout and breakout != self.previous_break and breakout == direction
                        and round(mean - 4 * cost, 8) >= 0 and round(abs(move) - 4 * mean, 8) >= 0
                        and direction * (self.closes[-1] - self.closes[-6]) < 0):
                    pullback = direction
        self.previous_break, self.prior = breakout, tight
        self.closes.append(close)
        if len(self.widths) == 60:
            self.width -= self.widths[0]
        self.widths.append(high - low)
        self.width += high - low
        return direction, wide, pullback


def order(label, frame, strength):
    _, _, _, ready, _, sides, sources, _, _, rejection = frame
    if not ready:
        return 0, None, None
    direction, wide, pullback = strength
    side, source = sides.get("all_signals", 0), sources.get("all_signals")
    if not side and rejection:
        side, source = rejection, "rejection"
    if not side and label in EXTRA and pullback:
        side, source = pullback, "pullback"
    if not side:
        return 0, None, None
    if label.endswith("direction"):
        large = direction == side
    elif label.endswith("range"):
        large = wide
    else:
        large = True
    return side, source, 20 if large else 10


def simulate(bars, stress=False, extra=False, start=START):
    studies = [Study(label, stress, 20, start) for label in (EXTRA if extra else BASE)]
    detector = Strength()
    last_day = previous = ""
    for frame in frames(bars, midnight_utc(start)):
        if frame is None:
            return None
        common, day, _, ready, _, sides, _, _, _, rejection = frame
        previous = common[0]
        first = day != last_day
        if first:
            today = date.fromisoformat(day)
            for s in studies:
                s.roll(today)
            last_day = day
        strength = detector.update(frame)
        possible = ready and (sides.get("all_signals") or rejection or (extra and strength[2]))
        for study in studies:
            if first or possible or study.busy:
                side, source, ounces = order(study.label, frame, strength)
                study.advance(frame, side, source, signal_ounces=ounces)
    if not previous:
        return None
    for study in studies:
        a = study.chain.accounts[-1]
        if a.status == "pending":
            a.end = previous
    return studies


def main(stress=False, extra=False):
    studies = simulate((bar for bar in rows() if bar[0] >= "2019"), stress, extra)
    if studies:
        folder = ROOT / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        prefix = f"m1_ftmo_strength_{'extra' if extra else 'base'}_{'stress' if stress else 'normal'}"
        reports(studies, folder, prefix, include_lots=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--extra", action="store_true", help="Allow pullback continuation entries")
    main(**vars(parser.parse_args()))
