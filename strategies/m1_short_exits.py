"""Replay failed breakdown exits with python -m strategies.m1_short_exits."""

import csv

from .m1_risk_study import PlannedBook, ROOT, rows, simulate


class ShortExitBook(PlannedBook):
    def __init__(self, mode):
        super().__init__(0.5)
        self.mode = mode
        self.exit_signals = []
        self.decision = None

    def plan(self, stamp, close, spread, event, signal):
        super().plan(stamp, close, spread, event, signal)
        if self.side != -1:
            return
        if self.cover_pending:
            self.decision = (stamp, "confirmed_low")
            return
        if self.mode == "original":
            return
        support, high, buffer = self.short_levels
        level = {"support": support, "buffer": support + buffer, "high": high}[self.mode]
        if close > level:
            self.cover_pending = True
            self.decision = (stamp, self.mode)

    def finish(self, stamp, fill):
        levels = self.short_levels if self.side == -1 else ("", "", "")
        self.exit_signals.append((*levels, *(self.decision or ("", "stop"))))
        self.decision = None
        self.short_levels = None
        super().finish(stamp, fill)


def main():
    books = {mode: ShortExitBook(mode) for mode in ("original", "support", "buffer", "high")}
    if not simulate(rows(), volume_books=books):
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "m1_short_exit_summary.csv").open("w", encoding="utf-8", newline="") as summary, (
        folder / "m1_short_exit_trades.csv"
    ).open("w", encoding="utf-8", newline="") as ledger:
        stats, detail = csv.writer(summary), csv.writer(ledger)
        stats.writerow(("mode", "exit_year", "trades", "shorts", "early_exits", "total_R",
                        "short_R", "stress_R", "short_stress_R", "full_m1_dd_R", "open_side"))
        detail.writerow(("mode", "signal_utc", "entry_utc", "side", "entry", "initial_stop",
                         "support", "break_high", "buffer", "cover_signal_utc", "reason",
                         "exit_utc", "exit", "net_R", "stress_R"))
        for mode, book in books.items():
            records = list(zip(book.trades, book.results, book.exit_signals, strict=True))
            for trade, result, decision in records:
                detail.writerow((mode, trade.signal_utc, trade.entry_utc, trade.side, trade.entry,
                                 trade.initial_stop, *decision, trade.exit_utc, trade.exit, *result[2:]))
            for year in ["all", *sorted({t.exit_utc[:4] for t in book.trades})]:
                group = [x for x in records if year == "all" or x[0].exit_utc.startswith(year)]
                shorts = [x for x in group if x[0].side == "short"]
                early = sum(x[2][-1] == mode for x in shorts)
                values = [round(sum(x[1][i] for x in subset), 4)
                          for i in (2, 3) for subset in (group, shorts)]
                tail = [round(book.max_dd, 4), book.side] if year == "all" else ["", ""]
                stats.writerow((mode, year, len(group), len(shorts), early, *values, *tail))
                if year == "all":
                    print(mode, len(group), len(shorts), early, *values, *tail)


if __name__ == "__main__":
    main()
