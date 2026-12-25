"""Causal M1 location diagnostics and entry filters for the rejection baseline."""

import csv
from collections import Counter, defaultdict, deque
from datetime import datetime

from .m1_compression import Channel
from .m1_ftmo import PRAGUE
from .m1_ftmo_acceleration import MINUTE
from .m1_ftmo_activity import robust_windows
from .m1_ftmo_intraday import beijing_cutoff
from .m1_ftmo_sequence import START, midnight_utc
from .m1_ftmo_weekly import Study, reports
from .m1_reclaim import ROOT


HORIZON = 15
OUTCOMES = ("up", "down", "quiet", "volatile")
RULES = ("with_rejection", "position_confirm", "position_energy", "position_odds")
FEATURES = ("location", "active", "impulse", "compressed", "prior_high", "prior_low",
            "mean_range", "compression_ratio", "tick_ratio", "move_5", "preceding_move_5")


def location(high, low, close, top, bottom):
    if close > top:
        return "break_high"
    if close < bottom:
        return "break_low"
    if high > top and low < bottom:
        return "both_edges"
    if high > top:
        return "failed_high"
    if low < bottom:
        return "failed_low"
    if close > top - (top - bottom) / 4:
        return "upper"
    if close < bottom + (top - bottom) / 4:
        return "lower"
    return "middle"


def describe(history, top, bottom, high, low, close, ticks):
    # The channel and all reference widths end before this bar.
    width = sum(r[2] for r in history) / 60
    recent = sum(r[2] for r in history[-15:]) / 15
    earlier = sum(r[2] for r in history[:-15]) / 45
    squeeze = recent / earlier if earlier else 1.0
    ref = sum(r[3] for r in history[:-4]) / 56
    activity = (sum(r[3] for r in history[-4:]) + ticks) / 5 / ref if ref else 1.0
    move = close - history[-5][1]
    prior = history[-5][1] - history[-10][1]
    impulse = 0
    if abs(move) > abs(prior) and abs(move) >= 2 * width:
        impulse = 1 if move > 0 else -1
    return (location(high, low, close, top, bottom), int(activity >= 1.5), impulse,
            int(squeeze <= 0.75), top, bottom, width, squeeze, activity, move, prior)


def outcome(start, width, future):
    last = start
    distance = 0
    high = low = start
    for hi, lo, close in future:
        distance += abs(close - last)
        last = close
        high, low = max(high, hi), min(low, lo)
    move = last - start
    if abs(move) >= 2 * width and abs(move) >= 0.30 * distance and move:
        label = "up" if move > 0 else "down"
    else:
        label = "volatile" if high - low >= 6 * width else "quiet"
    return label, move, high - start, low - start


class History:
    """Only completed quote days are visible to today's decisions."""
    def __init__(self):
        self.days = deque()
        self.totals = defaultdict(Counter)
        self.today = defaultdict(Counter)

    def finish_day(self):
        if self.today:
            self.days.append(self.today)
            for key, counts in self.today.items():
                self.totals[key].update(counts)
            if len(self.days) > 120:
                for key, counts in self.days.popleft().items():
                    self.totals[key].subtract(counts)
        self.today = defaultdict(Counter)

    def observe(self, key, result):
        for n in range(1, 5):
            self.today[key[:n]][result] += 1

    def match(self, key):
        for n in range(4, 0, -1):
            c = self.totals[key[:n]]
            size = sum(c.values())
            if size >= 40:
                return (n, size, *(c[name] for name in OUTCOMES))
        return (0, 0, 0, 0, 0, 0)


def choices(side, source, features, match, close, high, low):
    zone, active, impulse, compressed = features[:4]
    if source == "rejection":
        confirm = zone == ("failed_low" if side > 0 else "failed_high")
        energy = confirm and side * (close - (high + low) / 2) > 0
    else:
        confirm = zone == ("break_high" if side > 0 else "break_low")
        energy = confirm and impulse == side and (active or compressed)
    _, count, up, down, _, _ = match
    return True, confirm, energy, not count or side * (up - down) > 0


class Positions:
    def __init__(self):
        self.past = History()
        self.last = self.day = None
        self.results = []
        self.diagnostics = []
        self.latest = None

    def update(self, now, day, minute, cutoff, bar, ticks, signal, ready):
        stamp, _, high, low, close = bar[:5]
        if self.day != day:
            self.past.finish_day()
        if self.day != day or now - self.last != MINUTE:
            self.levels = Channel(60)
            self.prior = deque(maxlen=60)
            self.path = deque(maxlen=HORIZON)
            self.pending = deque()
            self.next_sample = {}
            self.index = 0
        self.day, self.last = day, now
        self.latest = None
        self.path.append((high, low, close))
        if minute >= cutoff:
            self.pending.clear()
        if self.pending and self.pending[0][0] == self.index:
            _, when, price, features, sample, candidate = self.pending.popleft()
            result = outcome(price, features[6], self.path)
            if sample:
                self.past.observe(features[:4], result[0])
            if candidate:
                self.results.append((when, stamp, *result))
        flags = (True, False, False, True)
        if len(self.prior) == 60 and minute < cutoff:
            top, bottom = self.levels.bounds()
            zone = location(high, low, close, top, bottom)
            sample = ready and self.index >= self.next_sample.get(zone, 0)
            f = describe(list(self.prior), top, bottom, high, low, close, ticks)
            match = self.past.match(f[:4])
            self.latest = (stamp, close, *f, *match)
            if sample:
                self.next_sample[zone] = self.index + HORIZON
            if sample or signal:
                self.pending.append((self.index + HORIZON, stamp, close, f, sample, bool(signal)))
            if signal:
                side, source = signal
                flags = choices(side, source, f, match, close, high, low)
        if signal:
            self.diagnostics.append((stamp, *signal, close, *(self.latest[2:] if self.latest else
                                     ("missing", *("",) * 10, 0, 0, 0, 0, 0, 0)), *map(int, flags[1:])))
        self.levels.add(self.index, high, low)
        self.prior.append((stamp, close, high - low, ticks))
        self.index += 1
        return flags

def simulate(bars, signals, start=START):
    groups = [[Study(label, stress, 20, start) for label in RULES] for stress in (False, True)]
    begin = midnight_utc(start)
    positions = Positions()
    last_day = previous = ""
    spread = 0.20
    for stamp, op, high, low, close, ticks, points, _ in bars:
        if stamp <= previous:
            print("Non-increasing timestamp", stamp)
            return None
        previous = stamp
        now = datetime.fromisoformat(stamp).astimezone(PRAGUE)
        day, minute = now.date().isoformat(), now.hour * 60 + now.minute
        cutoff = beijing_cutoff(now)
        first = day != last_day
        if first:
            trail, count, last_day = Channel(60), 0, day
            if stamp >= begin:
                for group in groups:
                    for study in group:
                        study.roll(now.date())
        op, high, low, close = float(op), float(high), float(low), float(close)
        next_spread = max(0.20, float(points) * 0.01)
        common = (stamp, op, high, low, close, spread, next_spread, None, False, None)
        spread = next_spread
        trail.add(count, high, low)
        count += 1
        ready = count >= 180 and minute < cutoff - 1
        signal = signals.get(stamp) if ready and stamp >= begin else None
        flags = positions.update(now, day, minute, cutoff, common, int(ticks), signal, ready)
        if stamp < begin:
            continue
        if first or signal or any(s.busy for group in groups for s in group):
            frame = (common, day, minute, ready, cutoff, {}, {}, trail.bounds(), None, 0)
            for group in groups:
                for study, allowed in zip(group, flags):
                    side, source = signal if signal and allowed else (0, None)
                    if first or side or study.busy:
                        study.advance(frame, side, source)
    if not previous or previous < begin:
        return None
    for group in groups:
        for s in group:
            a = s.chain.accounts[-1]
            if a.status == "pending":
                a.end = previous
    return groups, positions


def write_table(path, fields, data):
    with path.open("w", encoding="utf-8", newline="") as file:
        out = csv.writer(file)
        out.writerow(fields)
        out.writerows(data)


def main():
    folder = ROOT / "reports"
    source = folder / "m1_ftmo_adaptive_normal_signals.csv"
    if not source.exists():
        print("Generate the candidate signal ledger with python -B -m strategies.m1_ftmo_adaptive")
        return
    with source.open(encoding="utf-8") as f:
        signals = {r["signal_utc"]: (int(r["side"]), r["source"]) for r in csv.DictReader(f)}
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        result = simulate((r for r in reader if r[0] >= "2019"), signals)
    if not result:
        return
    groups, positions = result
    if len(positions.diagnostics) != len(signals):
        print("Signal ledger does not match quotes")
        return
    for cost, group in zip(("normal", "stress"), groups):
        prefix = f"m1_ftmo_position_{cost}"
        reports(group, folder, prefix)
        robust_windows(folder, prefix)
    fields = (*FEATURES, "match_depth", "samples", *OUTCOMES)
    write_table(folder / "m1_ftmo_position_signals.csv",
                ("signal_utc", "side", "source", "close", *fields, "confirm", "energy", "odds"),
                positions.diagnostics)
    write_table(folder / "m1_ftmo_position_outcomes.csv",
                ("signal_utc", "observed_utc", "outcome", "move", "high_delta", "low_delta"),
                positions.results)
    write_table(folder / "m1_ftmo_position_latest.csv", ("stamp_utc", "close", *fields),
                [positions.latest] if positions.latest else [])


if __name__ == "__main__":
    main()
