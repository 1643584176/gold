"""Prospective observations of three-hour price paths. No trade or side selection."""
from collections import Counter, defaultdict, deque

import numpy as np

from .m1_directional import threshold
from .m1_market import get_day, prefix, quote_index, save
from .m1_setup import span


HOURS = (3, 6, 9, 12, 15, 18)


def past(day, hour):
    """The hour ending at the observation, without reading the next price."""
    end = 60*hour
    k = int(day.times.searchsorted(end))
    if k < 60 or k > min(day.cutoff, len(day.q.close)):
        return None
    if not np.array_equal(day.times[k-60:k], np.arange(end-60, end)):
        return None
    high, low = (a[k-60:k].reshape(6, 10) for a in (day.q.high, day.q.low))
    widths = high.max(axis=1)-low.min(axis=1)
    return (tuple(map(int, widths)), int(high.max()-low.min()),
            int(day.q.close[k-1]-day.q.op[k-60]))


def features(observed, history):
    """Count blocks wider than their own 20-session UTC reference."""
    widths, full, change = observed
    ref = np.median(np.asarray(history), axis=0)
    count = int(np.count_nonzero(widths > ref))
    return dict(blocks=widths, medians2=(2*ref).astype(int).tolist(), active=count,
                broad=count >= 5, width=full, change=change)


def outcome(day, hour, unit):
    """Score both directions from the next Bid open, retaining unresolved windows."""
    start = 60*hour
    k = int(day.times.searchsorted(start))
    end = k+180
    if end > day.cutoff or not np.array_equal(day.times[k:end], np.arange(start, start+180)):
        return None
    q = day.q
    price = int(q.op[k])
    change = q.close[k:end]-price
    result = dict(open=price, reach=False, side=0, minute=None, first_unit=None, shallow=False)
    for side, adverse in ((1, price-q.low[k:end]), (-1, q.high[k:end]-price)):
        hits = np.flatnonzero(side*change >= 4*unit)
        if not hits.size:
            continue
        result["reach"] = True
        i = int(hits[0])
        # The adverse extreme in the target bar occurs by its close.
        if int(adverse[:i+1].max()) >= unit:
            continue
        # Measure pullbacks from previous completed closes, including the origin.
        best = np.maximum.accumulate(np.r_[0, side*change[:i]])
        first = int(np.flatnonzero(side*change[:i+1] >= unit)[0])
        result.update(side=side, minute=i+1, first_unit=first+1,
                      shallow=bool((best+adverse[:i+1]).max() < unit))
        break
    return result


def collect(index, warmup, start, stop):
    daily = deque(maxlen=20)
    prior = {h: deque(maxlen=20) for h in HOURS}
    rows, rejected = [], Counter()
    for date in sorted(index):
        if not warmup <= date < stop:
            continue
        day = get_day(date, index)
        if not 0 < day.cutoff < len(day.times):
            continue
        if date >= start:
            rejected["days"] += 1
        for hour in HOURS:
            observed = past(day, hour)
            if observed is None:
                if date >= start:
                    rejected["incomplete_past"] += 1
                continue
            history = prior[hour]
            if date >= start and len(history) == len(daily) == 20:
                unit = threshold(daily)
                info = features(observed, history)
                k = int(day.times.searchsorted(hour*60))
                closed = past(prefix(day, k), hour)
                if closed != observed or features(closed, history) != info:
                    print("Closed-bar mismatch", date, hour)
                    return None
                later = outcome(day, hour, unit)
                rows.append(dict(date=date, hour=hour, unit=unit, **info, future=later))
                if later is None:
                    rejected["incomplete_future"] += 1
            elif date >= start:
                rejected["warmup"] += 1
            history.append(observed[0])
        daily.append(span(day))
    return dict(coverage=rejected, rows=rows)


def counts(rows):
    outcomes = [r["future"] for r in rows if r["future"] is not None]
    up = sum(o["side"] == 1 for o in outcomes)
    down = sum(o["side"] == -1 for o in outcomes)
    return dict(scored=len(outcomes), unknown=len(rows)-len(outcomes), up=up, down=down,
                moves=up+down, reach=sum(o["reach"] for o in outcomes),
                shallow=sum(o["shallow"] for o in outcomes))


def bucket(row):
    return row["hour"], min(4, row["width"]//row["unit"])


def compare(rows):
    """Standardize controls to the alert mix, excluding strata without controls."""
    strata = defaultdict(lambda: ([], []))
    for r in rows:
        if r["future"] is not None:
            strata[r["date"][:4], bucket(r)][int(r["broad"])].append(r["future"])
    n = actual = 0
    expected = 0.0
    for others, alerts in strata.values():
        if not others or not alerts:
            continue
        n += len(alerts)
        actual += sum(bool(o["side"]) for o in alerts)
        expected += len(alerts)*sum(bool(o["side"]) for o in others)/len(others)
    return dict(n=n, actual=actual, expected=expected)


def summary(rows):
    return dict(all=counts(rows), broad=counts([r for r in rows if r["broad"]]),
                other=counts([r for r in rows if not r["broad"]]), matched=compare(rows))


def forecast(training, rows):
    """Freeze frequencies for an entire year. Shrink sparse groups to their parent."""
    totals = defaultdict(Counter)

    def update(batch):
        for r in batch:
            if r["future"] is None:
                continue
            h, band = bucket(r)
            for key in ((), (h,), (h, band), (h, band, r["broad"])):
                totals[key]["n"] += 1
                totals[key]["hits"] += bool(r["future"]["side"])

    def estimate(key, mean):
        group = totals[key]
        return (group["hits"]+20*mean)/(group["n"]+20)

    update(training)
    scores = {}
    for year in sorted({r["date"][:4] for r in rows}):
        batch = [r for r in rows if r["date"].startswith(year)]
        losses = []
        for r in batch:
            h, band = bucket(r)
            clock = totals[(h,)] or totals[()]
            if not clock["n"]:
                continue
            p = clock["hits"]/clock["n"]
            q = estimate((h, band), p)
            r["forecast"] = [p, q, estimate((h, band, r["broad"]), q)]
            if r["future"] is not None:
                hit = bool(r["future"]["side"])
                losses.append([(v-hit)**2 for v in r["forecast"]])
        if losses:
            scores[year] = np.mean(losses, axis=0).tolist()
        update(batch)
    return scores


def main():
    index = quote_index()
    training = []
    for name, warmup, start, stop in (("early", "2016-10-01", "2017-01-01", "2020-01-01"),
                                      ("main", "2019-10-01", "2020-01-01", "2026-12-24")):
        data = collect(index, warmup, start, stop)
        if not data:
            return
        rows = data["rows"]
        data["summary"] = summary(rows)
        # Exploratory check: no full-size range or even one unit of net movement yet.
        data["small_net"] = summary([r for r in rows if r["width"] < 4*r["unit"]
                                     and abs(r["change"]) < r["unit"]])
        data["years"] = {y: summary([r for r in rows if r["date"].startswith(y)])
                         for y in sorted({r["date"][:4] for r in rows})}
        if name == "early":
            training = rows
        else:
            data["brier"] = forecast(training, rows)
        print(save("large_move_"+name, data), data["coverage"], data["summary"], flush=True)


if __name__ == "__main__":
    main()
