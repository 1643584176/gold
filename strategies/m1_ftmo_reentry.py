"""Run python -B -m strategies.m1_ftmo_reentry for a paired entry and exit study."""

from itertools import takewhile

from .m1_compression import Channel
from .m1_ftmo_breakout import market
from .m1_ftmo_sequence import START, Sequence, midnight_utc, write
from .m1_reclaim import ROOT, rows


class Pullback:
    """Arm on a pullback in an ordered trend. Consume only the first closing break."""

    def __init__(self):
        self.fast = self.mid = self.slow = None
        self.armed = 0
        self.channel = Channel(60)

    def update(self, i, high, low, close):
        if self.fast is None:
            self.fast = self.mid = self.slow = close
        self.fast += (close - self.fast) * 2 / 181
        self.mid += (close - self.mid) * 2 / 1441
        self.slow += (close - self.slow) * 2 / 5761
        side = 1 if self.fast > self.mid > self.slow else -1 if self.fast < self.mid < self.slow else 0
        signal = 0
        if self.armed != side or side * (close - self.mid) <= 0:
            self.armed = 0
        if i >= self.channel.size and side and side * (close - self.mid) > 0:
            top, bottom = self.channel.bounds()
            if side * (close - self.fast) <= 0:
                self.armed = side
            elif self.armed and (close > top if side > 0 else close < bottom):
                signal, self.armed = side, 0
        self.channel.add(i, high, low)
        return signal


def tighten(book, close, spread):
    """Once a close reaches 2R, trail half the favorable excursion, never loosening."""
    mark = close + (spread if book.side < 0 else 0)
    gain = book.side * (mark - book.entry)
    if gain >= 2 * book.risk:
        candidate = (book.entry + mark) / 2
        if book.side * (candidate - book.stop) > 0:
            book.stop = candidate


class Variant(Sequence):
    def __init__(self, label, stress=False, start=START):
        super().__init__("filtered", stress, start)
        self.label = label
        self.pullback = label in ("pullback", "both")
        self.lock = label in ("lock", "both")

    def process(self, bar, extra):
        self.step(bar)
        if not self.accounts:
            return
        a = self.accounts[-1]
        if a.status != "pending":
            return
        b = a.book
        stamp, _, _, _, close, _, spread, _, buy, sell, _, bounds, gap = bar
        if b.side:
            if self.lock:
                tighten(b, close, spread)
        elif self.pullback and extra and not (b.pending or buy or sell):
            top, bottom = bounds
            if gap >= top - bottom:
                a.decide(stamp, close, spread, None, False, None, extra, bounds)
                if b.pending:
                    a.source = "pullback"


def simulate(bars, start=START):
    paths = [Variant(label, stress, start) for stress in (False, True)
             for label in ("filtered", "pullback", "lock", "both")]
    detector = Pullback()
    last = ""
    for i, bar in enumerate(market(bars)):
        if bar is None:
            return None
        last = bar[0]
        extra = detector.update(i, bar[2], bar[3], bar[4])
        for path in paths:
            path.process(bar, extra)
    for path in paths:
        if path.accounts and path.accounts[-1].status == "pending":
            path.accounts[-1].end = last
    return [path for path in paths if path.accounts]


def main(earlier=False):
    cutoff = midnight_utc(START)
    bars = takewhile(lambda b: b[0] < cutoff, rows()) if earlier else rows()
    warmup = "2010" if earlier else "2019"
    paths = simulate((bar for bar in bars if bar[0] >= warmup), "2011-01-01" if earlier else START)
    if paths:
        folder = ROOT / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        write(paths, folder, "m1_ftmo_reentry_earlier" if earlier else "m1_ftmo_reentry")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--earlier", action="store_true", help="Use a separate 2011-2019 replay")
    main(parser.parse_args().earlier)
