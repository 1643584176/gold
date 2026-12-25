"""Compare short entry confirmation rules with python -m strategies.m1_short_entries."""

import csv
from datetime import datetime, timedelta

from .m1_risk_study import PlannedBook, ROOT, rows, simulate


class EntryRule:
    def __init__(self, mode):
        self.mode = mode
        self.waiting = False
        self.confirmed = {}

    def update(self, stamp, high, close, mean, event, setup, support):
        """Volume is checked on the original break only. No same-bar retest."""
        if setup:
            self.origin = stamp
            self.support = support
            self.break_close = close
            self.setup = setup
            if self.mode == "direct":
                return self.confirm(stamp)
            self.previous = datetime.fromisoformat(stamp)
            self.waiting = True
            return None
        if not self.waiting:
            return None
        now = datetime.fromisoformat(stamp)
        if (event or now - self.previous != timedelta(minutes=1) or close >= self.support
                or close >= mean or high >= self.setup[1]):
            self.waiting = False
            return None
        self.previous = now
        if self.mode == "follow":
            self.waiting = False
            if close < self.break_close:
                return self.confirm(stamp)
        elif self.mode == "retest" and high >= self.support:
            return self.confirm(stamp)
        return None

    def confirm(self, stamp):
        self.waiting = False
        self.confirmed[stamp] = (self.origin, self.support, self.break_close)
        return self.setup


def main():
    rules = {mode: EntryRule(mode) for mode in ("direct", "follow", "retest")}
    books = {mode: PlannedBook(0.5) for mode in rules}
    if not simulate(rows(), volume_books=books, entry_rules=rules):
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "m1_short_entry_summary.csv").open("w", encoding="utf-8", newline="") as summary, (
        folder / "m1_short_entry_trades.csv"
    ).open("w", encoding="utf-8", newline="") as ledger:
        stats, detail = csv.writer(summary), csv.writer(ledger)
        stats.writerow(("mode", "exit_year", "trades", "shorts", "short_win_pct", "total_R",
                        "short_R", "stress_R", "short_stress_R", "full_m1_dd_R", "open_side"))
        detail.writerow(("mode", "break_utc", "support", "break_close", "signal_utc", "signal_close",
                         "entry_utc", "side", "entry", "initial_stop", "exit_utc", "exit", "net_R", "stress_R"))
        for mode, book in books.items():
            records = list(zip(book.trades, book.results, strict=True))
            for t, r in records:
                origin = rules[mode].confirmed[t.signal_utc] if t.side == "short" else ("", "", "")
                detail.writerow((mode, *origin, t.signal_utc, r[0], t.entry_utc, t.side, t.entry,
                                 t.initial_stop, t.exit_utc, t.exit, r[2], r[3]))
            for year in ["all", *sorted({t.exit_utc[:4] for t in book.trades})]:
                group = [x for x in records if year == "all" or x[0].exit_utc.startswith(year)]
                shorts = [x for x in group if x[0].side == "short"]
                win = round(100 * sum(r[2] > 0 for _, r in shorts) / len(shorts), 2) if shorts else ""
                values = [round(sum(r[i] for _, r in subset), 4)
                          for i in (2, 3) for subset in (group, shorts)]
                tail = [round(book.max_dd, 4), book.side] if year == "all" else ["", ""]
                stats.writerow((mode, year, len(group), len(shorts), win, *values, *tail))
                if year == "all":
                    print(mode, len(group), len(shorts), win, *values, *tail)


if __name__ == "__main__":
    main()
