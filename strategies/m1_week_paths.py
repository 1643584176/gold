"""Monday uncertainty and Friday reversals. Price diagnostics, no trading signals."""
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from .m1_clock_replay import PERIODS
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day, parse_start
from .m1_stop_pair_scores import intervals


def walk(day, unit, week_open):
    """Restart at the actual close after every completed unit. No jump interpolation."""
    cutoff = min(day.cutoff, int(day.times.searchsorted(19*60+45)))
    price, opening = int(day.q.op[0]), "unresolved"
    previous, away, back, gaps = 0, 0, 0, 0
    last_back = None
    for j, close in enumerate(day.q.close[:cutoff].tolist()):
        if j and day.times[j]-day.times[j-1] != 1:
            gaps += 1
            price = int(day.q.op[j])
            previous = 0
            last_back = None
            if opening == "unresolved":
                opening = "gap"
        if abs(close-price) < unit:
            continue
        side = 1 if close > price else -1
        if previous and opening == "unresolved":
            opening = "reverse" if side != previous else "continue"
        # Only hindsight identifies the final completed step. Never use it as a signal.
        last_back = None
        if previous and abs(price-week_open) >= unit:
            last_back = int(side*(price-week_open) < 0)
            back += last_back
            away += 1-last_back
        previous, price = side, close
    return dict(opening=opening, away=away, back=back, gaps=gaps, last_back=last_back,
                back_share=back/(away+back) if back+away else None)


def outside(day, prior, unit):
    """An outside open can re-enter or extend by one unit before the first gap."""
    low, high = prior
    op = int(day.q.op[0])
    side = 1 if op > high else -1 if op < low else 0
    if not side:
        return "inside"
    for i, price in enumerate(day.q.close[:day.cutoff]):
        if i and day.times[i]-day.times[i-1] != 1:
            return "gap"
        if side*(price-(high if side > 0 else low)) <= 0:
            return "return"
        if side*(price-op) >= unit:
            return "extend"
    return "unresolved"


def contrast(rows, key):
    """Give each week equal weight and resample whole months with the within-week pair."""
    dates, stats = [], []
    by_week = defaultdict(dict)
    for d, r in rows.items():
        by_week[r["week"]][r["weekday"]] = (d, r)
    for group in by_week.values():
        if set(group) != set(range(5)):
            continue
        def value(i):
            v = group[i][1]
            if key == "opening":
                return {"reverse": 1, "continue": 0}.get(v[key])
            return v[key]
        a = value(0 if key == "opening" else 4)
        control = [value(i) for i in (1, 2, 3)]
        if a is None or None in control:
            continue
        dates.append(group[0][0])
        stats.append([1., a, mean(control)])
    stats = np.asarray(stats)
    if not len(stats):
        return None
    def diff(t):
        return (t[1]-t[2])/t[0]
    return dict(weeks=len(stats), observed=stats[:, 1].mean(), midweek=stats[:, 2].mean(),
                delta=diff(stats.sum(axis=0)), month=intervals(dates, stats, diff),
                years={year: diff(stats[[d.startswith(year) for d in dates]].sum(axis=0))
                       for year in sorted({d[:4] for d in dates})})


def run():
    idx = read("quote_index")
    if idx["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for period, warmup, start, end in PERIODS:
        scale = read(f"base_{period}_scale")
        rows, week, zone, last = {}, None, None, None
        for d in sorted(idx["days"]):
            if not warmup <= d < end:
                continue
            day = get_day(d, idx["days"])
            now, q = parse_start(d), day.q
            w = now.strftime("%G-%V")
            if week != w:
                prior, zone = zone, None
                anchor, week = int(q.op[0]), w
            if d >= start:
                u = scale[d]["unit"]
                row = walk(day, u, anchor)
                row.update(weekday=now.weekday(), week=week, week_open=anchor, unit=u,
                           jump=int(q.op[0])-last)
                if now.weekday() == 0 and prior is not None:
                    row["outside"] = outside(day, prior, u)
                rows[d] = row
            lo, hi, last = int(q.low.min()), int(q.high.max()), int(q.close[-1])
            zone = (lo, hi) if zone is None else (min(lo, zone[0]), max(hi, zone[1]))
        if list(rows) != list(scale):
            return None
        stats = {k: contrast(rows, k) for k in ("opening", "back_share", "last_back")}
        stats["monday"] = Counter(r["outside"] for r in rows.values() if "outside" in r)
        print(period, stats, flush=True)
        write(f"revisit_{period}_week", dict(stats=stats, rows=rows))
    return True


if __name__ == "__main__":
    print(run())
