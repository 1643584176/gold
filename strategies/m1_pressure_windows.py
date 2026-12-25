"""Independent first-account checks for 7 and 14 calendar days, without pooling accounts."""

import csv
from datetime import date, timedelta

from .m1_ftmo import INITIAL
from .m1_pressure import Pressure, PressureReplay, ROOT, simulate
from .m1_spike_response import RECENT, START


class Windows:
    def __init__(self, label, stress, start):
        self.label, self.stress = label, stress
        self.day, self.next_start = "", date.fromisoformat(start)
        self.active = {}
        self.results = []
        self.busy = False
        self.accounts = []  # No continuous account in this replay.

    def roll(self, today):
        while self.next_start <= today:
            day = self.next_start
            for length in (7, 14):
                origin = day - timedelta(days=length)
                path = self.active.get(origin)
                if path is None:
                    continue
                a = path.accounts[0] if path.accounts else None
                peak = max([INITIAL, *a.settlements]) if a else INITIAL
                status = a.status if a else "pending"
                self.results.append((origin.isoformat(), length, status, a.end if a else "",
                                     round(peak - INITIAL, 2), round(a.equity - INITIAL, 2) if a else 0,
                                     a.max_daily if a else 0, a.book.side if a else 0))
                if length == 14:
                    del self.active[origin]
            self.active[day] = PressureReplay(self.label, self.stress, day.isoformat())
            self.next_start += timedelta(days=1)

    def process(self, quote, signal, bounds, force):
        # All observations are between UTC midnight and the Beijing liquidation
        # boundary, which fall on the same Prague date. Count non-quoting days too.
        day = quote[0][:10]
        if day != self.day:
            self.roll(date.fromisoformat(day))
            self.day = day
        if not self.busy and not signal:
            return
        self.busy = False
        for p in self.active.values():
            a = p.accounts[0] if p.accounts else None
            if a and a.status != "pending":
                continue
            if not signal and not (a and (a.book.side or a.book.pending)):
                continue
            p.process(quote, signal, bounds, force)
            a = p.accounts[0]
            if a.status == "pending" and (a.book.side or a.book.pending):
                self.busy = True


def main():
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        groups = simulate(reader, (START,), rules=("skip", "skip_near"), detector=Pressure, replay=Windows)
    if not groups:
        return
    with (folder / "m1_pressure_windows.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(("cost", "rule", "start_prague", "days", "status", "terminal_utc",
                      "peak_closed_gain", "end_gain", "max_daily_loss", "open_side"))
        for p in groups[START]:
            key = ("stress" if p.stress else "normal", p.label)
            out.writerows((*key, *row) for row in p.results)
            for start in (START, RECENT):
                for length in (7, 14):
                    samples = [r for r in p.results if r[0] >= start and r[1] == length]
                    if samples:
                        best = max(samples, key=lambda r: r[4])
                        print(*key, start, length, "best", best[0], best[4],
                              "target", sum(r[2] == "target_reached" for r in samples),
                              "failed", sum(r[2].startswith("failed") for r in samples))


if __name__ == "__main__":
    main()
