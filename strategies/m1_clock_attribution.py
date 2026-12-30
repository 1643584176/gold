"""Explain actual account differences. No outcome grouping feeds the trading rules."""
from collections import Counter, defaultdict, deque

from .m1_clock_audit import read
from .m1_market import FILES
from .m1_platform_clock import shift
from .m1_utc_market import utc_stamp, write


def past_ranges():
    """Common ex-ante volatility reference in USD cents per ounce, independent of fills."""
    bounds = read("audit")["coverage"]
    ranges = {}
    for path in FILES:
        with path.open(encoding="utf-8") as source:
            next(source)
            for line in source:
                if line[:10] < "2016-10-01":
                    continue
                stamp = utc_stamp(line[:25])
                d = stamp[:10]
                if d not in bounds or int(stamp[11:13])*60+int(stamp[14:16]) >= bounds[d]["planned"]:
                    continue
                _, _, high, low, _ = line.split(",", 4)
                hi, lo = round(float(high)*100), round(float(low)*100)
                first, last = ranges.get(d, (hi, lo))
                ranges[d] = max(first, hi), min(last, lo)
    history, past = deque(maxlen=20), {}
    for d, (hi, lo) in sorted(ranges.items()):
        if len(history) == 20:
            past[d] = sum(history)/20
        history.append(hi-lo)
    return past


def legs(name, platform):
    log = defaultdict(lambda: [[], []])
    for t in read(name+"_trades"):
        d = t["entry"][:10]
        minute = int(t["entry"][11:13])*60+int(t["entry"][14:16])
        log[d][int(minute+(shift(d) if platform else 0) >= 360)].append(t)
    return log


def classify(a, b):
    left, right = a[1][0], b[1][0]
    timing = "same" if left["entry"] == right["entry"] else "different"
    direction = "aligned" if left["side"] == right["side"] else "opposite"
    same_exit = all(left[k] == right[k] for k in ("entry", "price", "side", "stop", "exit", "fill"))
    if len(a[1]) == len(b[1]) == 1:
        retry = "none"
    else:
        source = "both" if min(len(a[1]), len(b[1])) > 1 else "utc" if len(a[1]) > 1 else "platform"
        retry = ("same_stop_" if same_exit else "different_stop_")+source
    def pnl(seq):
        return sum(t["pnl"] for t in seq)
    return dict(first=timing+"_"+direction, retry=retry, early=pnl(b[0])-pnl(a[0]),
                main=right["pnl"]-left["pnl"], extra=pnl(b[1][1:])-pnl(a[1][1:]))


def group(rows, key):
    totals = defaultdict(Counter)
    for row in rows.values():
        record = totals[row[key]]
        record["days"] += 1
        for name in ("early", "main", "extra", "delta"):
            record[name] += row[name]
    return totals


def compare(period, ranges):
    releases = {r["utc"][:10] for r in read("audit")["events"] if r["series"] != "March"}
    a, b = legs("utc_"+period, False), legs("platform_"+period, True)
    x, y = (read(m+"_"+period+"_books")["base-0-0"][-1] for m in ("utc", "platform"))
    if not a.keys() == b.keys() == x.keys() == y.keys():
        return None
    rows = {}
    for date in x:
        row = classify(a[date], b[date])
        delta = y[date]-x[date]
        if row["main"]+row["early"]+row["extra"] != delta:
            return None
        row.update(year=date[:4], delta=delta, prior=ranges[date],
                   volatility="high" if ranges[date] >= 5000 else "normal",
                   news=("uncovered" if period == "early" else "release" if date in releases else "other"))
        rows[date] = row
    return dict(rows=rows, totals={k: group(rows, k) for k in ("first", "retry", "year", "volatility", "news")})


def bridge():
    """Hold the legacy clock fixed for the first step. No legacy P&L is a corrected result."""
    names = ("legacy_main", "no_premarket", "platform_exit_main", "platform_main")
    books = {n: read(n+"_books")["base-0-0"] for n in names}
    dates = books[names[0]][-1]
    if any(v[-1].keys() != dates.keys() for v in books.values()):
        return None
    rows = {d: [books[n][-1][d] for n in names] for d in dates}
    windows = {n: {r[0][:10]: r for r in read(n+"_windows")} for n in names}
    common = set.intersection(*(set(v) for v in windows.values()))
    changes = {d: [windows[n][d] for n in names] for d in sorted(common)
               if any(windows[n][d][2] == "target_reached" for n in names)}
    return dict(order=names, daily=rows, windows=changes)


def run():
    ranges = past_ranges()
    result = {p: compare(p, ranges) for p in ("early", "main")}
    result["bridge"] = bridge()
    if all(result.values()):
        return write("clock_attribution", result)


if __name__ == "__main__":
    print(run())
