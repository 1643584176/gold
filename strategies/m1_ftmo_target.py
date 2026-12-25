"""Compare normal exits with a next-open exit after reaching the simulated net target."""

import csv
from datetime import datetime
from statistics import median

from .m1_ftmo import simulate
from .m1_reclaim import ROOT, rows


MONTHS = tuple(f"{year}-{month:02d}-01" for year in range(2024, 2027) for month in range(1, 13))


def elapsed_minutes(start, end):
    return int((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 60)


def compare(accounts):
    """Use the same eligible starts for each rule, even when targets were hit early."""
    cutoff = max(a.end for a in accounts)
    for mode in ("hybrid", "volume_half"):
        group = [a for a in accounts if a.mode == mode and a.start in MONTHS]
        for days in (90, 180, 365, None):
            limit = days * 1440 if days else None
            pairs = {}
            for a in group:
                if limit and elapsed_minutes(a.begin, cutoff) < limit:
                    continue
                minutes = elapsed_minutes(a.begin, a.end)
                reached = a.status == "target_reached" and (not limit or minutes <= limit)
                pairs.setdefault(a.start, {})[a.exit_at_target] = minutes if reached else None
            both = [p[False] - p[True] for p in pairs.values()
                    if p[False] is not None and p[True] is not None]
            yield (mode, days or "to_cutoff", len(pairs),
                   sum(p[False] is not None for p in pairs.values()),
                   sum(p[True] is not None for p in pairs.values()), len(both),
                   sum(delta > 0 for delta in both), sum(delta < 0 for delta in both),
                   median(both) if both else "")


def main():
    accounts = simulate(rows(), starts=(*MONTHS, "2026-10-24"), compare_exits=True)
    if not accounts:
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "m1_ftmo_target.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("start_prague", "strategy", "exit_rule", "status", "end_utc", "minutes",
                         "closed", "balance", "equity", "min_equity", "max_daily_loss",
                         "target_exits", "first_target_exit_utc", "open_side"))
        for a in accounts:
            writer.writerow((a.start, a.mode, "next_open" if a.exit_at_target else "original",
                             a.status, a.end, elapsed_minutes(a.begin, a.end), len(a.book.trades),
                             a.balance, a.equity, a.minimum, a.max_daily, len(a.target_exits),
                             a.target_exits[0] if a.target_exits else "", a.book.side))
    write_summary(folder, accounts)


def write_summary(folder, accounts):
    with (folder / "m1_ftmo_target_summary.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("strategy", "days", "starts", "original_reached", "next_open_reached",
                         "both_reached", "faster", "slower", "median_minutes_saved_if_both"))
        for row in compare(accounts):
            writer.writerow(row)
            print(*row)


if __name__ == "__main__":
    main()
