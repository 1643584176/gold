"""Closed H1/H4 averages and retracement depth at price-confirmed M1 pivots."""
from collections import defaultdict, deque

import numpy as np

from .m1_directional import changes, threshold
from .m1_market import get_day, quote_index, save
from .m1_setup import span


LEVELS = (382, 500, 618)


def completed(times, closes, width, past):
    """UTC buckets. Release each nonempty bucket at its scheduled end, never earlier."""
    buckets = times//width
    last = np.r_[np.flatnonzero(np.diff(buckets)), len(times)-1]
    deadlines = (buckets[last]+1)*width
    stream = np.r_[list(past), closes[last]]
    sums = np.r_[0, np.cumsum(stream, dtype=np.int64)]
    n = len(past)+np.searchsorted(deadlines, times+1, side="right")
    values = np.where(n >= 20, sums[n]-sums[np.maximum(0, n-20)], 0)
    return values, stream[-20:].tolist()


def level_band(pullback, drive, level):
    """A four-point central band and equal-width lower and upper controls."""
    if drive <= 0 or not 0 < pullback < drive:
        return None
    diff = 1000*pullback-level*drive
    if -60*drive <= diff < -20*drive:
        return "lower"
    if -20*drive <= diff < 20*drive:
        return "center"
    if 20*drive <= diff < 60*drive:
        return "upper"
    return "rest"


def geometry(closes, times, pivots, signal):
    if len(pivots) < 3:
        return None
    a, b, c = pivots
    if times[signal]-times[a] != signal-a:
        return None
    drive = abs(int(closes[b])-int(closes[a]))
    pullback = abs(int(closes[c])-int(closes[b]))
    return dict(drive=drive, pullback=pullback,
                bands=[level_band(pullback, drive, level) for level in LEVELS])


def observations(days):
    history = deque(maxlen=20)
    prior = {60: [], 240: []}
    for day in days:
        q, times, end = day.q, day.times, day.cutoff
        # Keep all historical quotes for the averages, even outside the trading window.
        averages = {}
        for width in prior:
            averages[width], prior[width] = completed(times, q.close, width, prior[width])
        if not 0 < end < len(times):
            continue
        if day.date >= "2017" and len(history) == 20:
            unit = threshold(history)
            moves = list(changes(q.close[:end-1], unit))
            pivots = deque(maxlen=3)
            for n, (a, b, side) in enumerate(moves):
                pivots.append(a)
                price = int(q.close[b])
                totals = [int(averages[w][b]) for w in (60, 240)]
                flags = [int(np.sign(side*(20*price-s))) if s else None for s in totals]
                row = dict(date=day.date, bar=q.stamps[b], price=price, side=side, unit=unit,
                           sma_sums=totals, alignment=flags,
                           pattern=geometry(q.close, times, pivots, b))
                k = b+1
                j = moves[n+1][1]+1 if n+1 < len(moves) else end
                row["large"] = (None if times[j]-times[a] != j-a else
                                bool(np.any(side*(q.close[k:j]-q.op[k]) >= 4*unit)))
                yield row
        history.append(span(day))


def count(rows):
    return [sum(r["large"] for r in rows), len(rows)]


def summary(rows):
    valid = [r for r in rows if r["large"] is not None]
    aligned = [r for r in valid if all(s in (-1, 1) for s in r["alignment"])]
    retraced = [r for r in valid if r["pattern"] and r["pattern"]["bands"][0] is not None]
    ma = {(str(h1)+","+str(h4)): count([r for r in aligned if r["alignment"] == [h1, h4]])
          for h1 in (1, -1) for h4 in (1, -1)}
    levels = {level: {name: count([r for r in retraced if r["pattern"]["bands"][i] == name])
                      for name in ("lower", "center", "upper", "rest")}
              for i, level in enumerate(LEVELS)}
    return dict(total=count(valid), unknown=len(rows)-len(valid), ma=ma,
                unclassified=len(valid)-len(aligned), retraced=count(retraced), levels=levels)


def scores(rows):
    """Predict next year's large-move frequency using only earlier years.

    Compare on the same events within each panel. A 20-event parent weight
    stabilizes small groups. The parent frequency always conditions on side.
    """
    result = {}
    for panel in ("ma", "retracement"):
        prior = defaultdict(lambda: [0, 0])
        annual = {}
        for year in sorted({r["date"][:4] for r in rows}):
            batch = []
            losses = []
            for r in rows:
                if not r["date"].startswith(year) or r["large"] is None:
                    continue
                h1, h4 = r["alignment"]
                if panel == "ma":
                    if h1 not in (-1, 1) or h4 not in (-1, 1):
                        continue
                    keys = [("h1", h1), ("h4", h4), ("both", h1, h4)]
                else:
                    p = r["pattern"]
                    if not p or p["bands"][0] is None:
                        continue
                    keys = [(v, p["bands"][i] == "center") for i, v in enumerate(LEVELS)]
                base = (r["side"],)
                groups = [base]+[base+key for key in keys]
                batch.append((groups, r["large"]))
                wins, total = prior[base]
                if year < "2020" or not total:
                    continue
                rate = wins/total
                predictions = [rate]
                for key in groups[1:]:
                    hits, n = prior[key]
                    predictions.append((hits+20*rate)/(n+20))
                losses.append([(p-r["large"])**2 for p in predictions])
            if losses:
                annual[year] = dict(n=len(losses), brier=np.mean(losses, axis=0).tolist())
            for groups, hit in batch:
                for key in groups:
                    prior[key][0] += hit
                    prior[key][1] += 1
        result[panel] = annual
    return result


def monthly_intervals(rows):
    """Resample calendar months, preserving events within each month."""
    groups = defaultdict(lambda: np.zeros((5, 2, 2), dtype=int))
    for r in rows:
        if r["date"] < "2020" or r["large"] is None:
            continue
        block = groups[r["date"][:7]]
        for i, sign in enumerate(r["alignment"]):
            if sign in (-1, 1):
                block[i, int(sign == 1)] += [r["large"], 1]
        if r["pattern"]:
            for i, band in enumerate(r["pattern"]["bands"], start=2):
                if band in ("lower", "center", "upper"):
                    block[i, int(band == "center")] += [r["large"], 1]
    if not groups:
        return {}
    n = len(groups)
    weights = np.random.default_rng(20261229).multinomial(n, np.full(n, 1/n), size=10000)
    totals = np.einsum("ij,jklm->iklm", weights, np.array(list(groups.values())))
    result = {}
    for i, key in enumerate(("h1", "h4", "382", "500", "618")):
        pairs = totals[:, i]
        valid = pairs[(pairs[:, :, 1] > 0).all(axis=1)]
        if len(valid):
            rates = valid[:, :, 0]/valid[:, :, 1]
            result[key] = np.quantile(100*(rates[:, 1]-rates[:, 0]), [.025, .975]).tolist()
    return result


def main():
    index = quote_index()
    days = (get_day(d, index) for d in sorted(index) if "2016-10-01" <= d <= "2026-12-23")
    rows = list(observations(days))
    early = summary([r for r in rows if r["date"] < "2020"])
    current = summary([r for r in rows if r["date"] >= "2020"])
    years = {y: summary([r for r in rows if r["date"].startswith(y)])
             for y in sorted({r["date"][:4] for r in rows})}
    print(save("swing_context", dict(early=early, main=current, years=years,
                                     scores=scores(rows), intervals=monthly_intervals(rows),
                                     observations=rows)))
    print(early, current)


if __name__ == "__main__":
    main()
