"""Compare fixed FTMO ledgers by completed accounts, separate from overlapping starts."""
from collections import Counter
from statistics import median

from .m1_fixed_clock import read, write
from .m1_profit_comparison import SOURCES
from .m1_recent import PERIOD
from .m1_window_ceiling import disjoint


def breakdown(ledger):
    counts, net = Counter(), Counter()
    wins, timeout, peaks, days = [], [], [], []
    for row, opened, peak in zip(ledger[0], ledger[1], ledger[4], strict=True):
        group = row[2]
        if group == "target_reached":
            if row[3] < 1_000_000 or opened < 4:
                return None
            wins.append(row[:2])
        elif group == "failed_timeout":
            group = "positive" if row[3] > 0 else "negative" if row[3] < 0 else "flat"
            timeout.append(row[3])
            peaks.append(peak)
            days.append(opened)
        elif group != "pending":
            return None
        counts[group] += 1
        net[group] += row[3]
    if sum(net.values()) != sum(ledger[-1].values()):
        return None
    return dict(wins=wins, passed=len(wins), ended=len(wins)+len(timeout),
                counts=counts, net=net, min_timeout_days=min(days, default=None),
                median_timeout=median(timeout) if timeout else None,
                best_timeout_peak=max(peaks, default=None), below_half=sum(v < 500000 for v in peaks))


def pool(start_dates, groups):
    """Even hindsight must choose one whole strategy for each start. Never splice trades."""
    universe = set(start_dates)
    if len(universe) != len(start_dates):
        return None
    wins = []
    for group in groups:
        if [r[0] for r in group] != start_dates:
            return None
        wins.extend(r for r in group if r[2] == "target_reached")
    dates = {r[0] for r in wins}
    return dict(starts=len(universe), covered=sorted(dates), missed=sorted(universe-dates),
                disjoint=disjoint(wins))


def run():
    baseline = read("base_recent_books")
    windows = read("base_recent_windows")
    catalog, groups = [], []
    for study in SOURCES:
        stem = study+"_recent_0_"
        books, stats, rolling = (read(stem+t) for t in ("books", "summary", "windows"))
        if rolling["base"] != windows or any(books.get(k) != v for k, v in baseline.items()):
            return None
        names = sorted({k.rsplit("-", 2)[0] for k in books})
        if set(names) != set(rolling):
            return None
        for m in names:
            if m == "base" and study != "pivot_race":
                continue
            cases = {}
            for k in baseline:
                key = m+k[4:]
                a = breakdown(books[key])
                if a is None or any(a[t] != stats[key][t] for t in ("passed", "ended")):
                    return None
                cases[k[5:]] = [a["passed"], a["ended"]]
            catalog.append(dict(study=study, mode=m, scenarios=cases,
                                default=breakdown(books[m+"-0-0"])))
            groups.append(rolling[m])
    coverage = pool([r[0] for r in windows], groups)
    if not coverage:
        return None
    print(len(catalog), len(coverage["covered"]), len(coverage["missed"]), len(coverage["disjoint"]))
    return write("pass_review_recent", dict(period=PERIOD, catalog=catalog, overlap=coverage))


if __name__ == "__main__":
    print(run())
