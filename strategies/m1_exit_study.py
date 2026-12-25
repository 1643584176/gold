"""Compare close-confirmed exits. Run python -m strategies.m1_exit_study."""

import csv
from datetime import datetime, timedelta

from .m1_risk_study import PlannedBook, ROOT, rows, simulate


class ExitBook(PlannedBook):
    def __init__(self, threshold=None, direction=0):
        super().__init__(0.5)
        self.threshold = threshold
        self.direction = direction
        self.paths = []

    def on_open(self, stamp, op, spread):
        super().on_open(stamp, op, spread)
        if self.side:
            self.best = self.worst = 0.0
            self.armed = ""

    def plan(self, stamp, close, spread, event, signal):
        super().plan(stamp, close, spread, event, signal)
        if not self.side:
            return
        # Net liquidation at a completed M1 close, excluding the exit bar.
        mark = close + (spread if self.side == -1 else 0)
        net = (self.side * (mark - self.entry) - self.slip) * self.qty
        self.best = max(self.best, net)
        self.worst = min(self.worst, net)
        if (self.threshold is None or self.direction not in (0, self.side)
                or self.cover_pending or self.armed or net < self.threshold):
            return
        # This update occurs after the current bar's stop check. Never loosen a stop.
        level = self.entry + self.side * self.slip
        if self.side * (level - self.stop) > 0:
            self.stop = level
            self.armed = stamp

    def finish(self, stamp, fill):
        if self.cover_pending:
            reason = "confirmed_low"
        elif self.armed and self.stop == self.entry + self.side * self.slip:
            reason = "breakeven_stop"
        else:
            reason = "initial_stop" if self.stop == self.initial else "trailing_stop"
        self.paths.append((self.best, self.worst, self.armed, reason))
        super().finish(stamp, fill)


def observe_recovery(bars, baseline, observations):
    """Read-only diagnostics after each closed trade, never used by a book."""
    pending = {}
    seen = 0
    minute = timedelta(minutes=1)
    for bar in bars:
        yield bar
        if pending:
            now = datetime.fromisoformat(bar[0])
            close = float(bar[4])
            spread = max(0.20, float(bar[6]) * 0.01)
            for i, previous in list(pending.items()):
                trade = baseline.trades[i]
                if now - previous != minute:
                    observations[i] = "incomplete"
                    del pending[i]
                    continue
                recovered = (close >= trade.entry + baseline.slip if trade.side == "long"
                             else close + spread <= trade.entry - baseline.slip)
                if recovered:
                    observations[i] = "yes"
                if now - datetime.fromisoformat(trade.exit_utc) >= 60 * minute:
                    if observations[i] != "yes":
                        observations[i] = "no"
                    del pending[i]
                else:
                    pending[i] = now
        if len(baseline.trades) > seen:
            if baseline.paths[seen][3] != "confirmed_low" and baseline.results[seen][2] < 0:
                observations[seen] = "incomplete"
                pending[seen] = datetime.fromisoformat(bar[0])
            seen += 1
    # Exclude all incomplete windows, even if recovery preceded a missing bar.
    for i in pending:
        observations[i] = "incomplete"


def main():
    baseline = ExitBook()
    books = {"original": baseline, "be1": ExitBook(1), "be2": ExitBook(2),
             "long_be1": ExitBook(1, 1), "short_be1": ExitBook(1, -1)}
    observations = {}
    if not simulate(observe_recovery(rows(), baseline, observations), volume_books=books):
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "m1_exit_summary.csv").open("w", encoding="utf-8", newline="") as summary, (
        folder / "m1_exit_trades.csv"
    ).open("w", encoding="utf-8", newline="") as ledger:
        stats, detail = csv.writer(summary), csv.writer(ledger)
        stats.writerow(("mode", "exit_year", "closed", "long_R", "short_R", "total_R",
                        "stress_R", "full_m1_dd_R", "open_side"))
        detail.writerow(("mode", "signal_utc", "side", "entry_utc", "entry", "initial_stop",
                         "exit_utc", "exit", "net_R", "stress_R", "best_close_R", "worst_close_R",
                         "armed_utc", "reason", "original_recovered_60m"))
        for name, book in books.items():
            records = list(zip(book.trades, book.results, book.paths, strict=True))
            for i, (trade, result, path) in enumerate(records):
                detail.writerow((name, trade.signal_utc, trade.side, trade.entry_utc, trade.entry,
                                 trade.initial_stop, trade.exit_utc, trade.exit, *result[2:], *path,
                                 observations.get(i, "") if book is baseline else ""))
            for year in ["all", *sorted({t.exit_utc[:4] for t in book.trades})]:
                group = [(t.side, r[2], r[3]) for t, r, _ in records
                         if year == "all" or t.exit_utc.startswith(year)]
                longs = sum(p for d, p, _ in group if d == "long")
                shorts = sum(p for d, p, _ in group if d == "short")
                totals = (longs, shorts, longs + shorts, sum(s for _, _, s in group))
                tail = [round(book.max_dd, 4), book.side] if year == "all" else ["", ""]
                stats.writerow([name, year, len(group), *(round(v, 4) for v in totals), *tail])
            print(name, len(records), round(book.balance, 3), round(book.max_dd, 3))


if __name__ == "__main__":
    main()
