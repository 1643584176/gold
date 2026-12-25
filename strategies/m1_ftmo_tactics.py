"""Fixed 0.2 lot M1 tests for reversal, same-day re-entry and trailing exits."""

import argparse
from collections import deque
from datetime import date, datetime

from .m1_compression import Channel
from .m1_ftmo import local_day
from .m1_ftmo_acceleration import MINUTE, frames
from .m1_ftmo_intraday import Intraday
from .m1_ftmo_sequence import START, midnight_utc
from .m1_ftmo_weekly import Study, reports
from .m1_reclaim import ROOT, rows


GROUPS = (("with_rejection", "fade", "resume"), ("trail", "trail_resume", "combined"))
FADE = {"fade", "combined"}
RESUME = {"resume", "trail_resume", "combined"}
TRAIL = {"trail", "trail_resume", "combined"}
SELECTIVE = ("trail_strong", "trail_weak")


class Conditions:
    def __init__(self):
        self.last = None

    def update(self, frame):
        common, day, _, ready, _, _, _, _, tight, _ = frame
        stamp, op, high, low, close, _, spread = common[:7]
        now = datetime.fromisoformat(stamp)
        if self.last is None or self.day != day or now - self.last != MINUTE:
            self.channel = Channel(30)
            self.closes, self.widths, self.changes = deque(), deque(), deque()
            self.width = self.distance = 0.0
            self.previous = self.count = 0
        self.last, self.day = now, day
        fade = resume = breakout = 0
        self.direction = 0
        midpoint = None
        if self.closes:
            change = abs(close - self.closes[-1])
            self.distance += change
            self.changes.append(change)
            if len(self.changes) > 30:
                self.distance -= self.changes.popleft()
        if self.count >= 15:
            breakout = 1 if close > self.prior[0] else -1 if close < self.prior[1] else 0
        if ready and self.count >= 30:
            move = close - self.closes[0]
            if move and round(3 * abs(move) - self.distance, 8) >= 0:
                self.direction = 1 if move > 0 else -1
        if ready and self.count >= 30 and round(self.width - 120 * (spread + 0.10), 8) >= 0:
            if breakout and breakout != self.previous and breakout == self.direction:
                resume = breakout
            if self.distance > 0 and round(5 * abs(move) - self.distance, 8) <= 0:
                top, bottom = self.channel.bounds()
                midpoint = (top + bottom) / 2
                if (high > top and low >= bottom and midpoint < close < top and close < op
                        and high - op >= (high - low) / 2):
                    fade = -1
                elif (low < bottom and high <= top and bottom < close < midpoint and close > op
                      and op - low >= (high - low) / 2):
                    fade = 1
        self.channel.add(self.count, high, low)
        self.count += 1
        self.previous, self.prior = breakout, tight
        self.closes.append(close)
        self.widths.append(high - low)
        self.width += high - low
        if len(self.closes) > 30:
            self.closes.popleft()
            self.width -= self.widths.popleft()
        return fade, midpoint, resume


def can_resume(a, day, stamp, close, side):
    if not a or a.status != "pending" or not a.book.trades or a.sources[-1] in ("fade", "resume"):
        return False
    prior = a.book.trades[-1]
    return (prior.exit_utc < stamp and local_day(prior.exit_utc) == day
            and prior.side == ("long" if side > 0 else "short")
            and prior.pnl_1oz * a.ounces > 2 * a.commission and side * (close - prior.exit) > 0)


def tighten(book, close, spread):
    mark = close + (spread if book.side < 0 else 0)
    if book.side * (mark - book.entry) >= 2 * book.risk:
        stop = mark - book.side * book.risk
        if book.side * (stop - book.stop) > 0:
            book.stop = stop


class TacticalPath(Intraday):
    def __init__(self, study, start):
        super().__init__(study.label, study.stress, start)
        self.ounces = study.ounces
        self.study = study
        self.midpoint = None
        self.exit_next = False
        self.trail_trade = self.label in TRAIL

    def process(self, bar, day, minute, ready, cutoff):
        a = self.accounts[-1] if self.accounts else None
        stamp, _, high, low, close, _, spread = bar[:7]
        source = self.study.source
        if self.exit_next:
            self.exit_next = False
            if a and a.status == "pending" and a.book.side and not a.target_pending and minute < cutoff:
                self.midpoint_exits.add(stamp)
                self.step(bar, force_exit=True)
                return
        if source in ("fade", "resume"):
            # Never let a new signal change the stop of an existing position.
            if (a and (a.book.side or a.book.pending)) or (
                    source == "resume" and not can_resume(a, day, stamp, close, bar[10])):
                bar = (*bar[:10], 0, bar[11], 0)
            elif source == "fade":
                bar = (*bar[:11], (high, low), 0)
        super().process(bar, day, minute, ready, cutoff)
        a = self.accounts[-1]
        if a.status != "pending":
            return
        b = a.book
        if b.pending:
            self.midpoint = self.study.midpoint if source == "fade" else None
            if self.label in SELECTIVE:
                strong = b.pending[1] == self.study.direction
                self.trail_trade = strong == (self.label == "trail_strong")
        if b.side:
            if a.source == "fade":
                self.exit_next = b.side * (close - self.midpoint) >= 0
            elif self.trail_trade:
                tighten(b, close, spread)


class TacticalStudy(Study):
    def new_path(self, start):
        return TacticalPath(self, start)

    def dispatch(self, frame, first, extra, direction=0):
        _, _, _, ready, _, sides, sources, _, _, rejection = frame
        fade, self.midpoint, resume = extra
        side = sides.get("all_signals", 0) if ready else 0
        source = sources.get("all_signals")
        if ready and not side:
            if rejection:
                side, source = rejection, "rejection"
            elif self.label in FADE and fade:
                side, source = fade, "fade"
            elif self.label in RESUME and resume:
                side, source = resume, "resume"
        if first or side or self.busy:
            self.source = source
            self.direction = direction
            self.advance(frame, side, source)


def simulate(bars, stress=False, trailing=False, start=START, *, selective=False):
    labels = SELECTIVE if selective else GROUPS[int(trailing)]
    studies = [TacticalStudy(label, stress, 20, start) for label in labels]
    detector = Conditions()
    previous = last_day = ""
    for frame in frames(bars, midnight_utc(start)):
        if frame is None:
            return None
        previous, day = frame[0][0], frame[1]
        first = day != last_day
        if first:
            today = date.fromisoformat(day)
            for study in studies:
                study.roll(today)
            last_day = day
        extra = detector.update(frame)
        for study in studies:
            study.dispatch(frame, first, extra, detector.direction)
    if not previous:
        return None
    for study in studies:
        account = study.chain.accounts[-1]
        if account.status == "pending":
            account.end = previous
    return studies


def main(stress=False, trailing=False, selective=False):
    studies = simulate((bar for bar in rows() if bar[0] >= "2019"), stress, trailing, selective=selective)
    if studies:
        folder = ROOT / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        group = "selective" if selective else "trail" if trailing else "base"
        prefix = f"m1_ftmo_tactics_{group}_{'stress' if stress else 'normal'}"
        reports(studies, folder, prefix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--trailing", action="store_true")
    group.add_argument("--selective", action="store_true")
    main(**vars(parser.parse_args()))
