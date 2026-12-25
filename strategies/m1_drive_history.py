"""Replay a return through a previously traded price inside the running range."""

import csv
from functools import partial
from typing import NamedTuple

from .m1_local_levels import LocalLevels, ROOT, Study, simulate, write_study


KINDS = ("single", "tested", "return", "deep", "shallow")
RULES = ("agree", "all_drives", *KINDS, "return_only", "tested_only", "single_only")


class Path(NamedTuple):
    name: str
    level: int
    width: int
    visits: int
    beyond: str
    back: str
    excursion: int


def history(bars, side, cost):
    """Only pre-impulse bars in cents. Normalize both sides to an upward break."""
    high = 2 if side == 1 else 1
    low = 3 - high
    channel = bars[-30:]
    level = max(side * b[high] for b in channel)
    width = level - min(side * b[low] for b in channel)
    retreat = max(cost + 1, (width + 1) // 2)
    visits = excursion = 0
    beyond = back = ""
    armed = True
    for b in bars:
        close = side * b[3] - level
        if close > cost:
            beyond, back = b[0], ""
            excursion = max(excursion, close)
        elif beyond and not back and close < -cost:
            back = b[0]
        if armed and side * b[high] >= level - cost:
            visits += 1
            armed = False
        elif not armed and close <= -retreat:
            # Require a separate completed bar before another visit counts.
            armed = True
    name = "return" if back else "tested" if visits >= 2 else "single"
    return Path(name, side * level, width, visits, beyond, back, excursion)


class DriveHistory(LocalLevels):
    def __init__(self, log=None):
        super().__init__()
        self.drive_log = log

    def update(self, stamp, high, low, close, moves, top, bottom, spread=0.20):
        wide = len(self.widths) == 30 and round((high - low) * 100) > max(self.widths)
        signals = super().update(stamp, high, low, close, moves, top, bottom, spread)
        base = signals.get("agree")
        if base:
            for name in ("all_drives", *KINDS):
                signals[name] = base
        if "drive" not in moves or "new_extreme" in moves or wide or len(self.bars) < 35:
            return signals
        _, side, stop = moves["drive"]
        cost = round(100 * (spread + 0.10))
        path = history(self.bars[:-5], side, cost)
        self.last_path = path
        name = path.name
        order = (f"{name}@{path.level / 100:.2f}", side, stop)
        signals[name + "_only"] = order
        if not base:
            signals["all_drives"] = signals[name] = order
            if name == "return":
                signals["deep" if path.excursion >= path.width else "shallow"] = order
        if self.drive_log:
            self.drive_log.writerow((stamp, side, self.bars[0][0], self.bars[-6][0],
                                     name, path.level / 100, path.width / 100, cost / 100,
                                     path.visits, path.beyond, path.back, path.excursion / 100,
                                     close, stop, bool(base)))
        return signals


def main():
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f, (
        folder / "m1_drive_history_signals.csv"
    ).open("w", encoding="utf-8", newline="") as trace:
        reader = csv.reader(f)
        next(reader)
        log = csv.writer(trace)
        log.writerow(("signal_utc", "side", "segment_start", "before_drive", "path", "level",
                      "width", "band", "visits", "last_beyond", "back_inside", "max_beyond",
                      "close", "stop", "base_priority"))
        groups = simulate(reader, rules=RULES, detector=partial(DriveHistory, log=log), replay=Study)
    write_study(groups, folder, "m1_drive_history")


if __name__ == "__main__":
    main()
