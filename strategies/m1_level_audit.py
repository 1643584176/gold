"""Stop the feed at each recent decision and compare full and shortened histories."""

import csv
from collections import defaultdict

from .m1_local_levels import LocalLevels, ROOT, simulate
from .m1_pressure import PressureReplay
from .m1_spike_response import RECENT


def pending(rows, rule):
    paths = simulate(rows, (RECENT,), rules=(rule,), detector=LocalLevels, replay=PressureReplay)
    if not paths or not paths[RECENT][0].accounts:
        return None
    account = paths[RECENT][0].accounts[-1]
    if account.book.side or not account.book.pending:
        return None
    stamp, side, stop = account.book.pending
    return stamp, side, stop, account.source


def audit(days, trades):
    for trade in trades:
        rule = trade["rule"]
        if trade["cost"] != "normal" or rule not in ("agree", "inside_only", "repeat"):
            continue
        stamp = trade["signal_utc"]
        prefix = [r for r in days[stamp[:10]] if r[0] <= stamp]
        expected = (stamp, 1 if trade["side"] == "long" else -1,
                    float(trade["initial_stop"]), trade["source"])
        actual = pending(prefix, rule)
        # These are independent cold starts of the agreement strategy. Each
        # includes the signal bar, and never the next minute's opening price.
        checks = []
        for n in (120, None):
            bars = prefix[-(n + 1):] if n else prefix
            order = pending(bars, "agree")
            checks.append(order[3] if order and order[:2] == expected[:2] else "")
        yield (rule, stamp, trade["side"], trade["source"], trade["initial_stop"],
               actual == expected, *checks, trade["net_usd"])


def main():
    folder = ROOT / "reports"
    days = defaultdict(list)
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row[0] >= RECENT:
                days[row[0][:10]].append(row)
    with (folder / f"m1_local_levels_{RECENT}_trades.csv").open(encoding="utf-8") as f, (
        folder / "m1_local_levels_audit.csv"
    ).open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("rule", "signal_utc", "side", "source", "initial_stop", "matched_pending",
                         "agree_prior_120_bars", "agree_full_day", "realized_later_usd"))
        writer.writerows(audit(days, csv.DictReader(f)))


if __name__ == "__main__":
    main()
