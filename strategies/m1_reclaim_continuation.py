"""Run python -m strategies.m1_reclaim_continuation for one shared M1 book."""

import csv
from collections import deque

from .m1_continuation import ContinuationBook, Detector
from .m1_reclaim import ROOT, rows


class HybridBook(ContinuationBook):
    def __init__(self):
        super().__init__()
        self.conflicts = []

    def decide(self, stamp, close, spread, event, buy, short):
        if self.side:
            if (self.side == 1 and short) or (self.side == -1 and buy):
                self.conflicts.append((stamp, "short" if self.side == 1 else "long", self.opened))
            # Only tighten the existing position's stop; no queued reversals.
            self.at_close(stamp, close, spread, event, None)
        elif buy and not short:
            self.plan(stamp, close, spread, event, True)
        elif short and not buy:
            self.at_close(stamp, close, spread, event, short)


def simulate(bars):
    book, detector = HybridBook(), Detector()
    prices, ranges = deque(), deque()
    total = movement = 0.0
    previous, spread = "", 0.20
    for i, (stamp, op, high, low, close, ticks, raw_spread, _) in enumerate(bars):
        if stamp <= previous:
            print("Non-increasing timestamp", stamp)
            return None
        previous = stamp
        if book.pending:
            book.on_open(stamp, float(op), spread)
        high, low = float(high), float(low)
        if book.side:
            book.check_stop(stamp, float(op), high, low, spread)
        close, spread = float(close), max(0.20, float(raw_spread) * 0.01)
        volatility = movement / 1440 if len(ranges) == 1440 else None
        event, setup = detector.update(i, stamp, close, int(ticks), volatility)
        ranges.append((high - low) / close)
        movement += ranges[-1]
        if len(ranges) > 1440:
            movement -= ranges.popleft()
        prices.append(close)
        total += close
        if len(prices) > 28800:
            total -= prices.popleft()
        if stamp < "2011":
            continue
        buy = (event and event[0] == 1 and len(prices) == 28800
               and close > total / 28800 and detector.swing.reclaimed(1, close))
        short = setup if setup and setup.side < 0 and all(setup.filters().values()) else None
        if book.side or buy or short:
            book.decide(stamp, close, spread, event, buy, short)
    if previous >= "2011":
        return book
    print("No evaluation data")


def main():
    book = simulate(rows())
    if book is None:
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    records = list(zip(book.trades, book.results, strict=True))
    with (folder / "m1_hybrid_trades.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("signal_utc", "side", "entry_utc", "entry", "initial_stop", "exit_utc",
                         "final_stop", "exit", "pnl_1oz", "signal_close", "net_R", "stress_R"))
        for t, r in records:
            writer.writerow((*t[:-1], r[0], r[2], r[3]))
    with (folder / "m1_hybrid_conflicts.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("blocked_signal_utc", "blocked_side", "occupied_since_utc"))
        writer.writerows(book.conflicts)
    with (folder / "m1_hybrid_summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("exit_year", "longs", "shorts", "win_pct", "long_R", "short_R", "net_R",
                         "stress_R", "full_m1_dd_R", "open_side", "open_mtm_R"))
        for year in ["all", *sorted({t.exit_utc[:4] for t in book.trades})]:
            group = [(t.side, r[2], r[3]) for t, r in records if year == "all" or t.exit_utc.startswith(year)]
            longs = [p for side, p, _ in group if side == "long"]
            shorts = [p for side, p, _ in group if side == "short"]
            wins = sum(p > 0 for _, p, _ in group)
            values = (sum(longs), sum(shorts), sum(longs) + sum(shorts), sum(s for _, _, s in group))
            line = [year, len(longs), len(shorts), round(wins * 100 / len(group), 2) if group else "",
                    *(round(x, 4) for x in values)]
            if year == "all":
                line.extend([round(book.max_dd, 4), book.side, round(book.open_mtm, 4)])
                print(*line, "blocked", len(book.conflicts))
            writer.writerow(line + [""] * (11 - len(line)))


if __name__ == "__main__":
    main()
