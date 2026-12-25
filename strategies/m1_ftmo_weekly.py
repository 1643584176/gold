"""Single-account replay and independent Prague-midnight starts for 7 and 14 calendar days."""

import argparse
import csv
from datetime import date, timedelta
from statistics import median

from .m1_ftmo import INITIAL, OUNCES
from .m1_ftmo_acceleration import frames
from .m1_ftmo_breakout import RECENT
from .m1_ftmo_intraday import Intraday, audit
from .m1_ftmo_sequence import START, midnight_utc, write
from .m1_ftmo_speed import write_milestones
from .m1_reclaim import ROOT, rows


RULES = ("fast_union", "all_signals", "with_rejection", "protect")
HORIZONS = (7, 14)
DAY = timedelta(days=1)


def path_for(label, stress, start, ounces):
    path = Intraday(label, stress, start)
    path.ounces = ounces
    return path


def snapshot(path, start, horizon):
    a = path.accounts[0] if path.accounts else None
    if not a:
        return (start, horizon, "pending", "", 0, 0, 0, INITIAL, 0, 0, 0)
    return (start, horizon, a.status, a.end, len(a.settlements),
            round(max([INITIAL, *a.settlements]) - INITIAL, 2), round(a.equity - INITIAL, 2),
            a.minimum, a.max_daily, a.gaps, a.book.side)


class Study:
    def new_path(self, start):
        return path_for(self.label, self.stress, start, self.ounces)

    def __init__(self, label, stress, ounces, start=START):
        self.label, self.stress, self.ounces = label, stress, ounces
        self.chain = self.new_path(start)
        self.day = date.fromisoformat(start)
        self.origins = {self.day: self.new_path(start)}
        self.results = []
        self.busy = False

    def roll(self, day):
        # A weekend is part of elapsed time even when no quotes arrive.
        while self.day < day:
            self.day += DAY
            for n in HORIZONS:
                origin = self.day - n * DAY
                if origin in self.origins:
                    self.results.append(snapshot(self.origins[origin], origin.isoformat(), n))
                    if n == max(HORIZONS):
                        del self.origins[origin]
            self.origins[self.day] = self.new_path(self.day.isoformat())

    def advance(self, frame, side, source, *, signal_ounces=None):
        common, day, minute, ready, cutoff, _, _, trail, tight, _ = frame
        bar = (*common, side, trail, 0)
        self.busy = False
        for p in (self.chain, *self.origins.values()):
            a = p.accounts[-1] if p.accounts else None
            if a and a.status != "pending" and (p is not self.chain or a.status != "target_reached"):
                continue
            if p is not self.chain and not side and (not a or not (a.book.side or a.book.pending)):
                continue
            p.process(bar, day, minute, ready, cutoff)
            a = p.accounts[-1]
            if a.status != "pending":
                if p is self.chain and a.status == "target_reached":
                    self.busy = True
                continue
            b = a.book
            if b.pending:
                a.source = source
                # The new close can size only the order for the next minute.
                if signal_ounces is not None:
                    a.ounces = signal_ounces
                    a.commission = signal_ounces / OUNCES if self.stress else 0.0
            if self.label == "protect" and b.side and b.side * (common[4] - b.entry) >= b.risk:
                # Decisions based on this close can first affect the next quote.
                if b.side > 0:
                    b.stop = max(b.stop, tight[1])
                else:
                    b.stop = min(b.stop, tight[0] + common[6])
            if b.side or b.pending:
                self.busy = True


def simulate(bars, ounces, stress, start=START):
    studies = [Study(label, stress, ounces, start) for label in RULES]
    last_day = previous = ""
    for frame in frames(bars, midnight_utc(start)):
        if frame is None:
            return None
        common, day, _, ready, _, sides, sources, _, _, rejection = frame
        previous = common[0]
        first = day != last_day
        if first:
            today = date.fromisoformat(day)
            for s in studies:
                s.roll(today)
            last_day = day
        for s in studies:
            base = "fast_union" if s.label == "fast_union" else "all_signals"
            side = sides.get(base, 0) if ready else 0
            source = sources.get(base)
            if ready and not side and s.label == "with_rejection" and rejection:
                side, source = rejection, "rejection"
            if first or side or s.busy:
                s.advance(frame, side, source)
    if not previous:
        return None
    for s in studies:
        a = s.chain.accounts[-1]
        if a.status == "pending":
            a.end = previous
    return studies


def reports(studies, folder, prefix, *, include_lots=False):
    paths = [s.chain for s in studies]
    write(paths, folder, prefix, include_lots=include_lots)
    audit(paths, folder, prefix)
    write_milestones(paths, folder, prefix)
    with (folder / f"{prefix}_starts.csv").open("w", encoding="utf-8", newline="") as detail, (
        folder / f"{prefix}_pace.csv"
    ).open("w", encoding="utf-8", newline="") as summary:
        ledger, stats = csv.writer(detail), csv.writer(summary)
        ledger.writerow(("rule", "start_prague", "days", "status", "terminal_utc", "closed",
                         "peak_closed_gain", "end_gain", "min_equity", "max_daily_loss", "gaps", "open_side"))
        stats.writerow(("rule", "period", "days", "starts", "targets", "failed", "hit_5k",
                        "best_start", "peak_closed_gain", "best_window_end", "median_end", "min_end",
                        "min_equity", "max_daily_loss"))
        for study in studies:
            ledger.writerows((study.label, *r) for r in study.results)
            for period, start in (("all", START), ("2026", "2026-01-01"), ("recent", RECENT)):
                for n in HORIZONS:
                    group = [r for r in study.results if r[0] >= start and r[1] == n]
                    if not group:
                        continue
                    best = max(group, key=lambda r: r[5])
                    gains = [r[6] for r in group]
                    stats.writerow((study.label, period, n, len(group), sum(r[2] == "target_reached" for r in group),
                                    sum(r[2].startswith("failed") for r in group), sum(r[5] >= 5000 for r in group),
                                    best[0], best[5], best[6], round(median(gains), 2), min(gains),
                                    min(r[7] for r in group), max(r[8] for r in group)))


def main(ounces, stress):
    studies = simulate((bar for bar in rows() if bar[0] >= "2019"), ounces, stress)
    if studies:
        folder = ROOT / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        reports(studies, folder, f"m1_ftmo_weekly_{ounces}oz_{'stress' if stress else 'normal'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ounces", type=int, choices=(10, 20), required=True)
    parser.add_argument("--stress", action="store_true")
    main(**vars(parser.parse_args()))
