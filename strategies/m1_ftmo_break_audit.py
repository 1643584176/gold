"""Retrospective checks only. Observed quote gaps never feed the trading calendar."""

import csv
from bisect import bisect_left
from collections import Counter
from datetime import datetime

from .m1_ftmo_breaks import CALENDAR, LIMIT, MINUTE
from .m1_ftmo_sequence import START, midnight_utc
from .m1_reclaim import ROOT


def gaps(stamps):
    previous = None
    for stamp in stamps:
        now = datetime.fromisoformat(stamp)
        if previous is not None and now - previous - MINUTE > LIMIT:
            yield previous, now
        previous = now


def check(entry, exit_time, stops, restarts):
    # The last quoted M1 and the first reopening M1 can both contain executions.
    i = bisect_left(stops, entry)
    missing = i < len(stops) and restarts[i] <= exit_time
    announced = any(known <= exit_time and entry < end and start <= exit_time
                    for known, start, end in CALENDAR.periods)
    blocked = CALENDAR.phase(entry.isoformat()) != "open"
    return missing, announced, blocked


def records(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def main():
    folder = ROOT / "reports"
    begin = midnight_utc(START)
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f:
        next(f)
        intervals = list(gaps(line[:25] for line in f if line[:25] >= begin))
    stops = [x for x, _ in intervals]
    restarts = [y for _, y in intervals]
    with (folder / "m1_ftmo_break_gaps.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(("last_m1_utc", "next_m1_utc", "missing_minutes"))
        for a, b in intervals:
            out.writerow((a.isoformat(), b.isoformat(), (b - a - MINUTE) // MINUTE))
    total = Counter()
    with (folder / "m1_ftmo_break_audit.csv").open("w", encoding="utf-8", newline="") as f, (
        folder / "m1_ftmo_break_findings.csv"
    ).open("w", encoding="utf-8", newline="") as details:
        out, issues = csv.writer(f), csv.writer(details)
        fields = ("trades", "quote_gaps", "scheduled_overlap", "blocked_entries", "open_positions",
                  "failed_breaks", "failed_unverified_gaps")
        out.writerow(("rule", "lots", "cost", *fields))
        issues.writerow(("rule", "lots", "cost", "entry_utc", "exit_utc", *fields[1:4]))
        for spec in records(folder / "m1_ftmo_catalog.csv"):
            key = spec["rule"], spec["lots"], spec["cost"]
            prefix = spec["report_prefix"]
            count = Counter()
            for t in records(folder / f"{prefix}_trades.csv"):
                if t["rule"] != spec["rule"]:
                    continue
                times = t["entry_utc"], t["exit_utc"]
                flags = check(*(datetime.fromisoformat(x) for x in times), stops, restarts)
                count["trades"] += 1
                if any(flags):
                    issues.writerow((*key, *times, *map(int, flags)))
                    count.update(dict(zip(fields[1:4], flags)))
            for a in records(folder / f"{prefix}_accounts.csv"):
                if a["rule"] == spec["rule"]:
                    count["open_positions"] += int(a["open_side"] != "0")
                    count["failed_breaks"] += int(a["status"] == "failed_market_break")
                    count["failed_unverified_gaps"] += int(a["status"] == "failed_unverified_gap")
            if count["trades"] != int(spec["trades"]):
                print("Trade count differs from catalog", key)
                return
            total.update(count)
            out.writerow((*key, *(count[k] for k in fields)))
    print(len(intervals), "observed quote gaps longer than two hours", dict(total))


if __name__ == "__main__":
    main()
