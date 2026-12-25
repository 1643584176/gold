"""Measure realized increments on an existing ledger, without restarting accounts."""

import csv
from datetime import datetime, timedelta
from statistics import median

from .m1_ftmo import PRAGUE
from .m1_ftmo_sequence import START, midnight_utc
from .m1_reclaim import ROOT


def windows(trades, end, start=START, *, daily=False):
    cutoff = datetime.fromisoformat(end)
    fills = [(datetime.fromisoformat(t["exit_utc"]), round(float(t["net_usd"]) * 100)) for t in trades]
    day = start
    while True:
        begin = datetime.fromisoformat(midnight_utc(day))
        until = begin + timedelta(days=90)
        if until > cutoff:
            break
        gain = peak = count = 0
        first = None
        for stamp, cents in fills:
            if stamp >= until:
                break
            if stamp < begin:
                continue
            count += 1
            gain += cents
            peak = max(gain, peak)
            if first is None and gain >= 100_000:
                first = int((stamp - begin).total_seconds() / 60)
        yield day, count, first, peak / 100, gain / 100
        current = datetime.fromisoformat(day)
        following = current + timedelta(days=1) if daily else (current + timedelta(days=32)).replace(day=1)
        day = following.date().isoformat()


def account_windows(account, trades):
    """Full 90-day periods only, with no transfer across account boundaries."""
    begin = datetime.fromisoformat(account["begin_utc"]).astimezone(PRAGUE)
    day = begin.date()
    if begin.time() != datetime.min.time():
        day += timedelta(days=1)
    return windows(trades, account["end_utc"], day.isoformat(), daily=True)


def daily_audit(prefix):
    folder = ROOT / "reports"
    with (folder / f"{prefix}_accounts.csv").open(encoding="utf-8") as file:
        accounts = list(csv.DictReader(file))
    with (folder / f"{prefix}_trades.csv").open(encoding="utf-8") as file:
        trades = list(csv.DictReader(file))
    with (folder / f"{prefix}_daily_90d.csv").open("w", encoding="utf-8", newline="") as file:
        out = csv.writer(file)
        fields = ("cost", "rule", "account")
        out.writerow((*fields, "windows", "hit_1k", "hit_5k", "hit_10k", "best_start_prague",
                      "max_gain", "best_window_end_gain", "median_end_gain", "min_end_gain"))
        for account in accounts:
            key = tuple(account[k] for k in fields)
            matching = (t for t in trades if tuple(t[k] for k in fields) == key)
            sample = list(account_windows(account, matching))
            if not sample:
                continue
            best = max(sample, key=lambda row: row[3])
            gains = [r[4] for r in sample]
            hits = [sum(r[3] >= level for r in sample) for level in (1000, 5000, 10000)]
            out.writerow((*key, len(sample), *hits, best[0], best[3], best[4],
                          round(median(gains), 2), min(gains)))


def main(prefix="m1_ftmo_speed", start=START):
    folder = ROOT / "reports"

    def read(suffix):
        with (folder / f"{prefix}_{suffix}.csv").open(encoding="utf-8") as file:
            return list(csv.DictReader(file))

    accounts, trades = read("accounts"), read("trades")
    with (folder / f"{prefix}_90d.csv").open("w", encoding="utf-8", newline="") as detail, (
        folder / f"{prefix}_pace.csv"
    ).open("w", encoding="utf-8", newline="") as summary:
        ledger, stats = csv.writer(detail), csv.writer(summary)
        ledger.writerow(("cost", "rule", "start_prague", "closed", "minutes_to_1k", "peak_gain", "end_gain"))
        stats.writerow(("cost", "rule", "period", "windows", "hit_1k", "end_above_1k", "hit_5k",
                        "hit_10k", "median_days_if_hit_1k", "max_gain", "median_end_gain", "min_end_gain"))
        for key in dict.fromkeys((a["cost"], a["rule"]) for a in accounts):
            def match(r):
                return (r["cost"], r["rule"]) == key
            cutoff = max(a["end_utc"] for a in accounts if match(a))
            series = list(windows(filter(match, trades), cutoff, start))
            ledger.writerows((*key, *row) for row in series)
            for label, subset in (("all", series), ("2025+", [r for r in series if r[0] >= "2025"])):
                if not subset:
                    continue
                times = [r[2] for r in subset if r[2] is not None]
                gains = [r[4] for r in subset]
                peaks = [r[3] for r in subset]
                stats.writerow((*key, label, len(subset), len(times), sum(g >= 1000 for g in gains),
                                sum(p >= 5000 for p in peaks), sum(p >= 10000 for p in peaks),
                                round(median(times) / 1440, 2) if times else "", max(peaks),
                                round(median(gains), 2), min(gains)))


if __name__ == "__main__":
    main()
