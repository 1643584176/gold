"""Directional changes on closed M1 bars. All prices and P&L are integer cents."""
import csv
import json
from collections import defaultdict, deque
from datetime import datetime, timedelta
from itertools import groupby
from statistics import median

import numpy as np

from .m1_idle_swing import SOURCE
from .m1_market import FILES, ROOT, session, save
from .m1_setup import span


def changes(closes, distance):
    """Yield (retrospective pivot, first confirmation bar, side) as prices arrive."""
    high = low = side = 0
    for i, price in enumerate(closes):
        if price > closes[high]:
            high = i
        if price < closes[low]:
            low = i
        if side != 1 and price - closes[low] >= distance:
            side, high = 1, i
            yield low, i, side
        elif side != -1 and closes[high] - price >= distance:
            side, low = -1, i
            yield high, i, side


def close_time(stamp):
    return (datetime.fromisoformat(stamp) + timedelta(minutes=1)).isoformat()


def pnl(q, k, j, d):
    spread = q.spread[k-1] if d > 0 else q.spread[j-1]
    return 20 * (d * (q.op[j] - q.op[k]) - spread - 20) - 400


def threshold(history):
    """One eighth of the mean range of the last 20 eligible days, rounded up."""
    return max(1, (sum(history) + 159) // 160)


def legs(day, history, base=None):
    q, t, end = day.q, day.times, day.cutoff
    total = sum(history)
    distance = threshold(history)
    # A decision on the last tradable close could only enter at liquidation.
    moves = list(changes(q.close[:end-1], distance))
    for n, (a, b, d) in enumerate(moves):
        k = b + 1
        j = moves[n+1][1] + 1 if n+1 < len(moves) else end
        path = d * (q.close[a:j] - q.close[a])
        peak = a + int(path.argmax())
        excursion = d * (q.close[k:j] - q.op[k])
        # Only a completed close can trigger an early exit. Wait for a new leg to re-enter.
        hits = np.flatnonzero(excursion >= distance)
        take = k + int(hits[0]) + 1 if hits.size else j
        cost = 40 + (q.spread[b] if d > 0 else q.spread[k:j])
        idle = None if base is None else int(not any(
            tr[0] <= q.stamps[k] <= tr[1] for tr in base))
        yield dict(date=day.date, side=d, prior_range=total/20,
                   band="low" if total < 50000 else "mid" if total < 100000 else "high",
                   threshold=distance, pivot_bar=q.stamps[a], peak_bar=q.stamps[peak],
                   pivot=q.close[a], peak=q.close[peak], amplitude=path.max(),
                   drawdown=(np.maximum.accumulate(path[:peak-a+1])-path[:peak-a+1]).max(),
                   confirmed=close_time(q.stamps[b]), signal_price=q.close[b],
                   entry=q.stamps[k], bid=q.op[k], exit=q.stamps[j], exit_bid=q.op[j],
                   missing_minutes=t[j]-t[a]-(j-a), idle=idle,
                   favorable=excursion.max(initial=0), adverse=-excursion.min(initial=0),
                   best_close_net_oz=(excursion-cost).max(),
                   take_exit=q.stamps[take], take_net=pnl(q, k, take, d),
                   follow=pnl(q, k, j, d), fade=pnl(q, k, j, -d))


def market(audit):
    previous = None
    for file in FILES:
        meta = json.loads(file.with_suffix(".csv.coverage.json").read_text(encoding="utf-8"))
        record = dict(bars=0, gaps_over_one_minute=0, largest_gap_minutes=0)
        audit[file.name] = record
        last = None
        with file.open(encoding="utf-8", newline="") as stream:
            lines = csv.reader(stream)
            next(lines)
            for stamp, rows in groupby(lines, key=lambda r: r[0][:10]):
                day = session(list(rows))
                first = datetime.fromisoformat(day.q.stamps[0])
                gaps = np.diff(day.times)
                if previous:
                    delta = int((first-previous).total_seconds() // 60)
                    if last:
                        gaps = np.append(gaps, delta)
                    else:
                        audit["seam_minutes"] = delta
                if not last:
                    record["first_utc"] = day.q.stamps[0]
                if (gaps <= 0).any() or (previous and first <= previous):
                    print("Out of order", stamp)
                    return
                last = previous = datetime.fromisoformat(day.last)
                record["last_utc"] = day.last
                record["bars"] += len(day.times)
                record["gaps_over_one_minute"] += int((gaps > 1).sum())
                record["largest_gap_minutes"] = max(record["largest_gap_minutes"], int(gaps.max(initial=0)))
                yield day
        record["matches"] = all(meta[key] == value for key, value in record.items())


def write_row(stream, writer, row):
    if writer is None:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader()
    writer.writerow(row)
    return writer


def scan():
    if not SOURCE.exists():
        print("Run python -B -X utf8 -m strategies.m1_baseline first")
        return
    baseline = json.loads(SOURCE.read_text(encoding="utf-8"))
    audit, history = {}, deque(maxlen=20)
    with (ROOT/"swing_days.partial").open("w", encoding="utf-8", newline="") as days, (
            ROOT/"swing_legs.partial").open("w", encoding="utf-8", newline="") as events:
        daily = event = None
        for day in market(audit):
            t, end = day.times, day.cutoff
            row = baseline.get(day.date)
            base = (row.get("both") or row["base"]) if row else None
            status = ("closed" if not end else "no_exit" if end == len(t)
                      else "warmup" if len(history) < 20 else "used")
            gaps = np.diff(t[:end+1])
            count = 0
            if status == "used":
                for leg in legs(day, history, base):
                    event = write_row(events, event, leg)
                    count += 1
            if status in ("warmup", "used"):
                history.append(span(day))
            daily = write_row(days, daily, dict(date=day.date, status=status, first=t[0],
                last=t[-1], cutoff=t[end] if end < len(t) else None, bars=end,
                gaps=(gaps > 1).sum(), max_gap=gaps.max(initial=0), signals=count))
    if all(audit.get(p.name, {}).get("matches") for p in FILES):
        for name in ("swing_days", "swing_legs"):
            (ROOT/(name+".partial")).replace(ROOT/(name+".csv"))
        print(save("swing_coverage", audit))
        return True
    print("Coverage mismatch", audit)


def structure(pivots, side):
    """Compare the two latest confirmed lows and highs at decision time."""
    if len(pivots) < 4:
        return "initial"
    a, b, c, d = pivots
    if side*(c-a) > 0 and side*(d-b) > 0:
        return "aligned"
    if side*(c-a) < 0 and side*(d-b) < 0:
        return "opposed"
    return "mixed"


def summarize():
    groups = defaultdict(list)
    pivots = deque(maxlen=4)
    previous = None
    with (ROOT/"swing_legs.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            year, side, band = row["date"][:4], row["side"], row["band"]
            period = "reference" if year >= "2020" else "early"
            values = (row["date"], *(int(row[key]) for key in
                      ("favorable", "adverse", "best_close_net_oz", "follow", "fade", "take_net")))
            gross = 20 * int(side) * (int(row["exit_bid"])-int(row["bid"]))
            values = (*values, gross)
            keys = [period, year, f"{year}/{side}", f"{year}/{side}/{band}",
                    f"{period}/{side}", f"{period}/{side}/{band}"]
            if previous != row["date"]:
                pivots.clear()
                previous = row["date"]
            pivots.append(int(row["pivot"]))
            shape = structure(pivots, int(side))
            keys.extend([f"{period}/{shape}", f"{period}/{shape}/{side}", f"{year}/{shape}"])
            if row["missing_minutes"] == "0":
                keys.append(period+"/continuous")
            if row["idle"] == "1":
                keys.extend(["idle", f"idle/{shape}", "idle/"+side, "idle/"+year, f"idle/{band}/{side}"])
            for key in keys:
                groups[key].append(values)
    output = {}
    for key, rows in sorted(groups.items()):
        dates, good, bad, best, follow, fade, take, gross = zip(*rows)
        daily = defaultdict(int)
        for stamp, amount in zip(dates, follow):
            daily[stamp] += amount
        output[key] = dict(n=len(rows), days=len(daily), favorable=median(good),
                           adverse=median(bad), best_net_oz=median(best),
                           positive_space=sum(x > 0 for x in best),
                           gave_back=sum(x > 0 and y <= 0 for x, y in zip(best, follow)),
                           take_net=sum(take),
                           gross_follow=sum(gross), follow=sum(follow), fade=sum(fade),
                           profitable_days=sum(x > 0 for x in daily.values()),
                           follow_ex_top5=sum(sorted(daily.values())[:-5]))
    print(save("swing_stats", output))


if __name__ == "__main__" and scan():
    summarize()
