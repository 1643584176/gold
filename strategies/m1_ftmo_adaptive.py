"""Walk-forward M1 regime and follow-through experiments on the existing entry signals."""

import argparse
import csv
from collections import defaultdict, deque
from datetime import date, datetime

from .m1_ftmo_acceleration import MINUTE, frames
from .m1_ftmo_activity import robust_windows
from .m1_ftmo_intraday import Intraday
from .m1_ftmo_sequence import START, midnight_utc
from .m1_ftmo_weekly import Study, reports
from .m1_reclaim import ROOT, rows


RULES = ("with_rejection", "regime_entry", "regime_exit", "regime_both", "recent_response")


class Environment:
    """Today's cutoffs are frozen using samples from up to 20 completed quote days."""
    def __init__(self):
        self.days = deque(maxlen=20)
        self.samples = []
        self.day = self.last = None
        self.low = self.high = None

    def update(self, stamp, day, close):
        now = datetime.fromisoformat(stamp)
        if self.day != day:
            if self.samples:
                self.days.append(self.samples)
            self.samples = []
            if len(self.days) == self.days.maxlen:
                data = sorted(x for session in self.days for x in session)
                self.low, self.high = data[len(data) // 3], data[2 * len(data) // 3]
        self.reset = day != self.day or now - self.last != MINUTE
        if self.reset:
            self.closes = deque()
            self.distance = self.count = 0
        self.day, self.last = day, now
        if self.closes:
            self.distance += abs(close - self.closes[-1])
        self.closes.append(close)
        if len(self.closes) > 31:
            first = self.closes.popleft()
            self.distance -= abs(self.closes[0] - first)
        self.efficiency = None
        self.count += 1
        if len(self.closes) < 31:
            return "unknown"
        move = close - self.closes[0]
        score = abs(move) / self.distance if self.distance > 1e-9 else 0.0
        self.efficiency = score
        if (self.count - 1) % 30 == 0:
            self.samples.append(score)
        if self.low is None:
            return "unknown"
        if score <= self.low:
            return "range"
        if score >= self.high:
            return "up" if move > 0 else "down"
        return "mixed"


def relation(state, side):
    if state in ("up", "down"):
        return "aligned" if side == (1 if state == "up" else -1) else "opposed"
    return state


def permit(state, side, source):
    context = relation(state, side)
    return context != "opposed" and (context != "range" or source == "rejection")


class Response:
    """Track 30-minute outcomes of signals, including those that were skipped."""
    def __init__(self):
        self.pending = deque()
        self.history = defaultdict(lambda: deque(maxlen=40))

    def update(self, env, common, cutoff, minute):
        stamp, op, _, _, close, spread, new_spread = common[:7]
        if env.reset or minute >= cutoff:
            self.pending.clear()
            return
        if self.pending and self.pending[-1][1] is None:
            record = self.pending[-1]
            record[1] = op + (spread if record[2] > 0 else 0)
        if self.pending and self.pending[0][0] <= env.last:
            _, entry, side, key, scale = self.pending.popleft()
            mark = close + (new_spread if side < 0 else 0)
            change = (side * (mark - entry) - 0.10) / scale
            self.history[key].append((stamp, max(-1.0, min(1.0, change))))

    def decide(self, env, state, side, source):
        key = (source, relation(state, side))
        prior = self.history[key]
        mean = sum(x[1] for x in prior) / len(prior) if prior else 0.0
        use = len(prior) < 20 or mean > 0
        if state != "unknown":
            self.pending.append([env.last + 30 * MINUTE, None, side, key, max(0.30, env.distance)])
        return use, len(prior), mean, prior[-1][0] if prior else ""


class AdaptivePath(Intraday):
    def __init__(self, study, start):
        super().__init__(study.label, study.stress, start)
        self.study, self.ounces = study, study.ounces
        self.exit_next = False

    def process(self, bar, day, minute, ready, cutoff):
        stamp, _, _, _, close, _, spread = bar[:7]
        a = self.accounts[-1] if self.accounts else None
        if self.exit_next:
            self.exit_next = False
            if (a and a.status == "pending" and a.book.side and not a.target_pending
                    and a.day == day and minute < cutoff):
                self.planned_exits[stamp] = "opposed"
                self.step(bar, force_exit=True)
                return
        super().process(bar, day, minute, ready, cutoff)
        a = self.accounts[-1]
        b = a.book
        if a.status != "pending" or not b.side:
            return
        context = relation(self.study.state, b.side)
        if context == "opposed":
            self.exit_next = True
        elif context == "range":
            mark = close + (spread if b.side < 0 else 0)
            if b.side * (mark - b.entry) >= b.risk:
                top, bottom = self.study.tight
                b.stop = max(b.stop, bottom) if b.side > 0 else min(b.stop, top + spread)


class AdaptiveStudy(Study):
    def new_path(self, start):
        if self.label in ("regime_exit", "regime_both"):
            return AdaptivePath(self, start)
        return super().new_path(start)


def simulate(bars, stress=False, start=START):
    studies = [AdaptiveStudy(label, stress, 20, start) for label in RULES]
    env, response = Environment(), Response()
    decisions = []
    previous = last_day = ""
    for frame in frames(bars, midnight_utc(start)):
        if frame is None:
            return None
        common, day, minute, ready, cutoff, sides, sources, _, tight, rejection = frame
        previous = common[0]
        first = day != last_day
        if first:
            today = date.fromisoformat(day)
            for s in studies:
                s.roll(today)
            last_day = day
        state = env.update(previous, day, common[4])
        response.update(env, common, cutoff, minute)
        side = sides.get("all_signals", 0) if ready else 0
        source = sources.get("all_signals")
        if ready and not side and rejection:
            side, source = rejection, "rejection"
        if side:
            allowed = permit(state, side, source)
            accept, n, mean, last = response.decide(env, state, side, source)
            decisions.append((previous, day, source, side, state, env.efficiency, env.low, env.high,
                              int(allowed), n, mean, last, int(accept)))
        for s in studies:
            if not (first or side or s.busy):
                continue
            take = side
            if side and ((s.label in ("regime_entry", "regime_both") and not allowed)
                         or (s.label == "recent_response" and not accept)):
                take = 0
            s.state, s.tight = state, tight
            if first or take or s.busy:
                s.advance(frame, take, source if take else None)
    if not last_day:
        return None
    for s in studies:
        a = s.chain.accounts[-1]
        if a.status == "pending":
            a.end = previous
    return studies, decisions


def main(stress=False):
    result = simulate((b for b in rows() if b[0] >= "2019"), stress)
    if result:
        studies, decisions = result
        folder = ROOT / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        prefix = f"m1_ftmo_adaptive_{'stress' if stress else 'normal'}"
        reports(studies, folder, prefix)
        robust_windows(folder, prefix)
        with (folder / f"{prefix}_signals.csv").open("w", encoding="utf-8", newline="") as file:
            out = csv.writer(file)
            out.writerow(("signal_utc", "day_prague", "source", "side", "state", "efficiency", "lower",
                          "upper", "regime_allowed", "observations", "mean_response", "last_observed_utc",
                          "response_allowed"))
            out.writerows(decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true")
    main(**vars(parser.parse_args()))
