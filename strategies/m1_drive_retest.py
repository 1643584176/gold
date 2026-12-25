"""Wait for a separate retest and resolution after returning through an old price."""

import csv
from functools import partial

from .m1_drive_history import DriveHistory, ROOT, Study, simulate, write_study


ADDONS = ("clear", "resume", "reject", "either", "held", "regained", "inside_band", "lost_band")
RULES = ("agree", "return", *ADDONS, "resume_only", "reject_only")


class Retest:
    """Use signed cents so the original impulse always points up."""

    def __init__(self, stamp, side, level, band):
        self.origin, self.side = stamp, side
        self.level, self.band = side * level, band
        self.test = None
        self.done = False

    def update(self, stamp, high, low, close):
        if self.done:
            return None
        if self.side < 0:
            high, low, close = -low, -high, -close
        upper, lower = self.level + self.band, self.level - self.band
        if self.test is None:
            if high < lower:
                self.done = True  # Skipped the entire band between quotes.
            elif low <= upper:
                self.test = stamp
                self.held = close > upper
                self.test_close = close
                self.cap, self.floor = max(high, upper), min(low, lower)
                self.peak, self.trough = high, low
            return None
        self.peak, self.trough = max(self.peak, high), min(self.trough, low)
        if self.floor <= close <= self.cap:
            return None
        self.done = True
        if close > self.cap:
            kind, side, stop = "held" if self.held else "regained", self.side, self.trough
        else:
            kind, side, stop = "reject", -self.side, self.peak
        return kind, (f"{kind}@{self.origin}", side, self.side * stop / 100)


class Response(DriveHistory):
    def __init__(self, log=None):
        super().__init__()
        self.watch = None
        self.log_response = log

    def update(self, stamp, high, low, close, moves, top, bottom, spread=0.20):
        orders = super().update(stamp, high, low, close, moves, top, bottom, spread)
        base = orders.get("agree")
        if base:
            for rule in ADDONS:
                orders[rule] = base
        _, l, h, c = self.bars[-1]
        if "drive" in moves:
            self.watch = None
            if "return_only" in orders:
                order = orders["return_only"]
                side, level = order[1], self.last_path.level
                band = round(100 * (spread + 0.10))
                if side * (c - level) > band:
                    orders["clear"] = base or order
                    self.watch = Retest(stamp, side, level, band)
        elif self.watch:
            w = self.watch
            event = w.update(stamp, h, l, c)
            if w.done:
                self.watch = None
            if event:
                kind, order = event
                route = "reject" if kind == "reject" else "resume"
                orders[route + "_only"] = order
                if not base:
                    orders[route] = orders[kind] = orders["either"] = order
                    if kind == "regained":
                        split = "lost_band" if w.test_close < w.level - w.band else "inside_band"
                        orders[split] = order
                if self.log_response:
                    self.log_response.writerow((w.origin, w.side, w.level * w.side / 100,
                                                w.band / 100, w.test, stamp, kind, close,
                                                order[1], order[2], bool(base), w.side * w.test_close / 100))
        return orders


def main():
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f, (
        folder / "m1_drive_retest_signals.csv"
    ).open("w", encoding="utf-8", newline="") as trace:
        reader = csv.reader(f)
        next(reader)
        log = csv.writer(trace)
        log.writerow(("drive_utc", "drive_side", "level", "band", "test_utc", "signal_utc",
                      "response", "close", "side", "stop", "base_priority", "test_close"))
        groups = simulate(reader, rules=RULES, detector=partial(Response, log=log), replay=Study)
    write_study(groups, folder, "m1_drive_retest")


if __name__ == "__main__":
    main()
