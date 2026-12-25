"""Compare additional post-midnight opportunities and tick activity on XAUUSD M1."""

import argparse
import csv
from collections import deque
from datetime import date, datetime, timedelta
from statistics import median

from .m1_ftmo_acceleration import MINUTE, frames
from .m1_ftmo_intraday import Intraday
from .m1_ftmo_sequence import START, midnight_utc
from .m1_ftmo_weekly import Study, reports
from .m1_reclaim import ROOT, rows


GROUPS = (("with_rejection", "extended", "late_activity"),
          ("activity", "day_plus", "extended_plus"), ("wide", "wide_plus"))


class Activity:
    """Compare the last five minutes of quote activity to the preceding hour."""
    def __init__(self):
        self.last = None

    def update(self, frame, ticks):
        common, day, minute, _, cutoff, _, _, _, tight, _ = frame
        stamp, _, high, low, close, _, spread = common[:7]
        now = datetime.fromisoformat(stamp)
        if self.last is None or self.day != day or now - self.last != MINUTE:
            self.count = self.previous = 0
            self.history = deque(maxlen=64)
        self.last, self.day = now, day
        self.wide = (len(self.history) >= 60 and
                     round(sum(b[1] for b in list(self.history)[-60:]) / 60 - 8 * (spread + 0.10), 8) >= 0)
        breakout = side = 0
        if self.count >= 15:
            top, bottom = self.prior
            breakout = 1 if close > top else -1 if close < bottom else 0
        if (breakout and breakout != self.previous and self.count >= 64
                and minute < cutoff - 1 and high > low):
            prior = list(self.history)
            # At t the baseline is t-64 through t-5. No future bars enter this comparison.
            background = sum(row[0] for row in prior[:60])
            current = ticks + sum(row[0] for row in prior[-4:])
            width = sum(row[1] for row in prior[:60]) / 60
            move = breakout * (close - prior[-5][2])
            edge = high - close if breakout > 0 else close - low
            if (background > 0 and 8 * current >= background and width >= 4 * (spread + 0.10)
                    and move >= 3 * width and 4 * edge <= high - low):
                side = breakout
        self.count += 1
        self.prior, self.previous = tight, breakout
        self.history.append((ticks, high - low, close))
        return side


def session(frame):
    # Prague local time, using the offset already built into each cutoff.
    return 19 * 60 <= frame[4]


def select(label, frame, activity, wide=False):
    _, _, _, ready, _, sides, sources, _, _, rejection = frame
    late = session(frame)
    if label in ("wide", "wide_plus"):
        if late and not wide:
            return 0, None
        label = "extended" if label == "wide" else "extended_plus"
    baseline = label != "activity" and (not late or label in ("extended", "extended_plus"))
    if ready and baseline:
        if sides.get("all_signals"):
            return sides["all_signals"], sources["all_signals"]
        if rejection:
            return rejection, "rejection"
    if activity and (label in ("activity", "extended_plus") or
                     (label == "late_activity" and late) or (label == "day_plus" and not late)):
        return activity, "activity"
    return 0, None


class SessionPath(Intraday):
    def process(self, bar, day, minute, ready, cutoff):
        # If quotes skipped a deadline, liquidate at the first quote. Keep the gap in the audit.
        a = self.accounts[-1] if self.accounts else None
        if a and a.book.side and cutoff >= 19 * 60 and a.book.opened[11:16] < "16:00":
            cutoff = minute
        super().process(bar, day, minute, ready, cutoff)


class SessionStudy(Study):
    def new_path(self, start):
        path = SessionPath(self.label, self.stress, start)
        path.ounces = self.ounces
        return path


def simulate(bars, stress=False, added=False, start=START, *, gated=False):
    paths = [SessionStudy(name, stress, 20, start) for name in GROUPS[2 if gated else int(added)]]
    detector = Activity()
    ticks = 0

    def observed():
        nonlocal ticks
        for bar in bars:
            ticks = int(bar[5])
            yield bar

    last_day = previous = ""
    for frame in frames(observed(), midnight_utc(start), after_midnight=True):
        if frame is None:
            return None
        previous, day = frame[0][0], frame[1]
        first = day != last_day
        if first:
            today = date.fromisoformat(day)
            for path in paths:
                path.roll(today)
            last_day = day
        extra = detector.update(frame, ticks)
        for study in paths:
            side, source = select(study.label, frame, extra, detector.wide)
            if first or side or study.busy:
                current = frame
                if source == "activity" and not frame[3]:
                    # The activity signal needs 64 earlier minutes, not the baseline's 180.
                    current = (*frame[:3], True, *frame[4:])
                study.advance(current, side, source)
    if not previous:
        return None
    for study in paths:
        account = study.chain.accounts[-1]
        if account.status == "pending":
            account.end = previous
    return paths


def robust_windows(folder, prefix):
    """Describe overlapping start dates and count non-overlapping successes separately."""
    with (folder / f"{prefix}_starts.csv").open(encoding="utf-8") as file:
        results = list(csv.DictReader(file))
    with (folder / f"{prefix}_checks.csv").open("w", encoding="utf-8", newline="") as file:
        output = csv.writer(file)
        output.writerow(("rule", "days", "period", "windows", "hits", "disjoint_hits", "exit_dates",
                         "peak_gain", "best_start", "median_end", "worst_end", "profitable_ends"))
        for rule in dict.fromkeys(r["rule"] for r in results):
            for n in (7, 14):
                sample = [r for r in results if r["rule"] == rule and int(r["days"]) == n]
                outside = [r for r in sample if r["start_prague"] >= "2026-04-01" or
                           date.fromisoformat(r["start_prague"]) + timedelta(days=n) <= date(2026, 3, 1)]
                for name, group in (("all", sample), ("outside_march_2026", outside),
                                    ("after_march_2026", [r for r in sample if r["start_prague"] >= "2026-04-01"])):
                    if not group:
                        continue
                    winners = [r for r in group if r["status"] == "target_reached"]
                    next_start = date.min
                    count = 0
                    for r in sorted(winners, key=lambda row: row["start_prague"]):
                        day = date.fromisoformat(r["start_prague"])
                        if day >= next_start:
                            count += 1
                            next_start = day + timedelta(days=n)
                    best = max(group, key=lambda r: float(r["peak_closed_gain"]))
                    gains = [float(r["end_gain"]) for r in group]
                    dates = sorted({r["terminal_utc"][:10] for r in winners})
                    output.writerow((rule, n, name, len(group), len(winners), count, " ".join(dates),
                                     best["peak_closed_gain"], best["start_prague"], round(median(gains), 2),
                                     min(gains), sum(x > 0 for x in gains)))


def main(stress=False, added=False, gated=False):
    studies = simulate((b for b in rows() if b[0] >= "2019"), stress, added, gated=gated)
    if studies:
        folder = ROOT / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        group = "gated" if gated else "added" if added else "base"
        prefix = f"m1_ftmo_activity_{group}_{'stress' if stress else 'normal'}"
        reports(studies, folder, prefix)
        robust_windows(folder, prefix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--added", action="store_true")
    group.add_argument("--gated", action="store_true")
    main(**vars(parser.parse_args()))
