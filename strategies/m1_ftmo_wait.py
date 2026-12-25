"""Compare waiting for acceptance or a retest only on active 60-minute breakouts."""

import argparse
import csv
from collections import deque
from datetime import datetime, timezone

from .m1_ftmo import PRAGUE
from .m1_ftmo_activity import robust_windows
from .m1_ftmo_breaks import CALENDAR, MINUTE
from .m1_ftmo_intraday import beijing_cutoff
from .m1_ftmo_sequence import START, midnight_utc
from .m1_ftmo_weekly import Study, reports
from .m1_reclaim import ROOT


RULES = ("with_rejection", "skip_active", "hold_active", "retest_active")
EMPTY = (0, None)


class Watch:
    def __init__(self):
        self.origin = None
        self.events = []

    def update(self, now, high, low, close, signal, ready):
        if not ready:
            self.origin = None
            return (EMPTY,) * 4
        if signal:
            # A new candidate supersedes any unfinished observation.
            self.origin = None
            side, source, level = signal
            if level is None:
                return ((side, source),) * 4
            self.origin = self.last = now
            self.side, self.level = side, level
            self.standing, self.retesting = True, True
            return (side, source), EMPTY, EMPTY, EMPTY
        if not self.origin:
            return (EMPTY,) * 4
        if now - self.last != MINUTE or now.date() != self.origin.date():
            self.origin = None
            return (EMPTY,) * 4
        self.last = now
        age = (now - self.origin) // MINUTE
        outside = self.side * (close - self.level) > 0
        self.standing &= outside
        hold = retest = EMPTY
        if self.standing and age == 2:
            hold = self.side, "held"
        touch = low <= self.level if self.side > 0 else high >= self.level
        if self.retesting and touch and outside:
            retest = self.side, "retested"
            self.retesting = False
        if hold[0] or retest[0]:
            self.events.append((self.origin.astimezone(timezone.utc).isoformat(),
                                now.astimezone(timezone.utc).isoformat(), self.side, self.level,
                                int(bool(hold[0])), int(bool(retest[0]))))
        if age >= 5 or (age >= 2 and not self.retesting):
            self.origin = None
        return EMPTY, EMPTY, hold, retest


def candidates(path):
    signals = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            side = int(row["side"])
            zone = "break_high" if side > 0 else "break_low"
            level = None
            if row["active"] == "1" and row["location"] == zone and row["source"] != "rejection":
                level = float(row["prior_high" if side > 0 else "prior_low"])
            signals[row["signal_utc"]] = side, row["source"], level
    return signals


def simulate(bars, signals, stress=False, start=START):
    studies = [Study(name, stress, 20, start) for name in RULES]
    watch = Watch()
    begin = midnight_utc(start)
    previous = day = ""
    spread = 0.20
    seen = 0
    for stamp, op, high, low, close, _, points, _ in bars:
        if stamp <= previous:
            print("Non-increasing timestamp", stamp)
            return None
        previous = stamp
        prior_spread, spread = spread, max(0.20, float(points) * 0.01)
        if stamp < begin:
            continue
        now = datetime.fromisoformat(stamp).astimezone(PRAGUE)
        first = now.date() != day
        if first:
            day = now.date()
            count = 0
            trail = deque(maxlen=60)
            for study in studies:
                study.roll(day)
        high, low = float(high), float(low)
        trail.append((high, low))
        count += 1
        signal = signals.get(stamp)
        if not (first or signal or watch.origin or any(s.busy for s in studies)):
            continue
        minute, cutoff = now.hour * 60 + now.minute, beijing_cutoff(now)
        ready = count >= 180 and minute < cutoff - 1 and CALENDAR.phase(stamp) == "open"
        close = float(close)
        if signal:
            seen += 1
        decisions = watch.update(now, high, low, close, signal, ready)
        common = (stamp, float(op), high, low, close, prior_spread, spread, None, False, None)
        bounds = max(t[0] for t in trail), min(t[1] for t in trail)
        frame = common, day.isoformat(), minute, ready, cutoff, {}, {}, bounds, None, 0
        for s, (side, source) in zip(studies, decisions):
            if first or side or s.busy:
                s.advance(frame, side, source)
    if not day or seen != len(signals):
        print("Candidate ledger does not match the replay")
        return None
    for s in studies:
        a = s.chain.accounts[-1]
        if a.status == "pending":
            a.end = previous
    return studies, watch.events


def main(stress=False):
    folder = ROOT / "reports"
    source = folder / "m1_ftmo_position_signals.csv"
    if not source.exists():
        print("Run python -B -m strategies.m1_ftmo_position first")
        return
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        result = simulate((r for r in reader if r[0] >= "2019"), candidates(source), stress)
    if result:
        studies, events = result
        prefix = f"m1_ftmo_wait_{'stress' if stress else 'normal'}"
        reports(studies, folder, prefix)
        robust_windows(folder, prefix)
        with (folder / f"{prefix}_confirmations.csv").open("w", encoding="utf-8", newline="") as f:
            out = csv.writer(f)
            out.writerow(("origin_utc", "signal_utc", "side", "level", "held", "retested"))
            out.writerows(events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true")
    main(**vars(parser.parse_args()))
