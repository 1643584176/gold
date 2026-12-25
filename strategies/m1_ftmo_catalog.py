"""Build a comparable ledger of M1 studies that have fresh 7/14-day accounts."""

import csv
from datetime import date, timedelta
from statistics import median

from .m1_reclaim import ROOT


def read(folder, prefix, suffix=""):
    with (folder / f"{prefix}{suffix}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def disjoint(starts, days):
    count, eligible = 0, date.min
    for stamp in sorted(starts):
        day = date.fromisoformat(stamp)
        if day >= eligible:
            count += 1
            eligible = day + timedelta(days=days)
    return count


def catalog(folder):
    groups = sorted({p.name[:-len("_starts.csv")] for p in folder.glob("m1_ftmo_*_starts.csv")},
                    key=lambda p: (not p.startswith("m1_ftmo_weekly_"), p))
    seen = {}
    for prefix in groups:
        if not prefix.endswith(("_normal", "_stress")):
            continue
        accounts = read(folder, prefix, "_accounts")
        trades = read(folder, prefix, "_trades")
        starts = read(folder, prefix, "_starts")
        for r in read(folder, prefix):
            rule, cost = r["rule"], r["cost"]
            def match(rows):
                return [x for x in rows if x["rule"] == rule]
            entries = match(trades)
            lots = "0.1" if "_10oz_" in prefix else "0.2"
            if "_strength_" in prefix and rule.endswith(("direction", "range")):
                lots = "0.1/0.2"
            durations = [int(a["minutes"]) for a in match(accounts) if a["status"] == "target_reached"]
            windows = match(starts)
            stats = []
            for n in (7, 14):
                sub = [w for w in windows if int(w["days"]) == n]
                hits = [w["start_prague"] for w in sub if w["status"] == "target_reached"]
                stats.extend((len(sub), len(hits), disjoint(hits, n)))
            later = [w for w in windows if w["days"] == "14" and w["start_prague"] >= "2026-04-01"]
            recent = [float(w["end_gain"]) for w in later if w["start_prague"] >= "2026-10-24"]
            key = rule, lots, cost
            values = (r["closed"], median(int(t["minutes"]) for t in entries) if entries else "",
                      r["net_usd"], r["recent_net_usd"], r["targets"], r["failed"],
                      round(min(durations) / 1440, 3) if durations else "", r["min_equity"],
                      r["max_daily_loss"], *stats, len(later), sum(w["status"] == "target_reached" for w in later),
                      max((float(w["peak_closed_gain"]) for w in later), default=""),
                      max((t["exit_utc"] for t in entries), default=""),
                      sum(int(a["risk_skips"]) for a in match(accounts)),
                      len(recent), sum(g > 0 for g in recent),
                      round(median(recent), 2) if recent else "", min(recent, default=""))
            if seen.get(key) == values:
                continue
            seen[key] = values
            yield (*key, *values, prefix)


def main():
    folder = ROOT / "reports"
    records = list(catalog(folder))
    if not records:
        print("No weekly replay files found")
        return
    with (folder / "m1_ftmo_catalog.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("rule", "lots", "cost", "trades", "median_minutes", "net_usd", "recent_net_usd",
                         "targets", "failed", "fastest_days", "min_equity", "max_daily_loss",
                         "starts_7d", "hits_7d", "disjoint_7d", "starts_14d", "hits_14d", "disjoint_14d",
                         "starts_14d_since_apr26", "hits_14d_since_apr26", "peak_14d_since_apr26",
                         "last_exit_utc", "risk_skips", "recent_starts_14d", "recent_positive_14d",
                         "recent_median_end_14d", "recent_min_end_14d", "report_prefix"))
        writer.writerows(records)
    print("Catalog rows", len(records))


if __name__ == "__main__":
    main()
