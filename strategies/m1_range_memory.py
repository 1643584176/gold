"""Test daily range persistence and calendar effects, without forecasting direction."""
from collections import defaultdict, deque
from statistics import median

import numpy as np

from .m1_directional import changes, threshold
from .m1_market import get_day, quote_index, save
from .m1_setup import span


def phase(date):
    return min(3, (int(date[-2:])-1)//10+1)


def profile(date, history):
    """Scale yesterday by the preceding 20 ranges, excluding yesterday itself."""
    values = [r["width"] for r in history]
    previous = values[-1]
    ref = median(values[-21:-1])
    typical = median(values[-20:])
    if min(ref, typical) <= 0:
        return None
    band = "small" if previous < .75*ref else "large" if previous >= 1.25*ref else "normal"
    return dict(date=date, phase=phase(date), previous=previous, previous_ref=ref,
                previous_gap=history[-1]["gap"], typical=typical, band=band)


def paths(day, unit):
    """Mirror swing_legs.csv, counting only continuous paths through the exit quote."""
    q, t, end = day.q, day.times, day.cutoff
    legs = list(changes(q.close[:end-1], unit))
    count = large = 0
    for n, (pivot, signal, side) in enumerate(legs):
        k = signal+1
        j = legs[n+1][1]+1 if n+1 < len(legs) else end
        if t[j]-t[pivot] != j-pivot:
            continue
        count += 1
        large += int(np.any(side*(q.close[k:j]-q.op[k]) >= 4*unit))
    return dict(legs=count, large=large)


def observations(days):
    history = deque(maxlen=21)
    for day in days:
        if not 0 < day.cutoff < len(day.times):
            continue
        info = profile(day.date, history) if len(history) == 21 and day.date >= "2017" else None
        width = span(day)
        gap = bool(np.any(np.diff(day.times[:day.cutoff+1]) != 1))
        if info:
            unit = threshold([r["width"] for r in list(history)[-20:]])
            yield dict(**info, width=width, gap=gap, ratio=width/info["typical"],
                       unit=unit, **paths(day, unit))
        history.append(dict(width=width, gap=gap))


def fit(rows):
    groups = defaultdict(list)
    for r in rows:
        for key in ((), (r["band"],), (r["band"], r["phase"])):
            groups[key].append(r["ratio"])
    return {k: median(v) for k, v in groups.items()}


def predict(rows):
    """Fit once at each year boundary. The 20-day scale keeps updating daily."""
    for year in sorted({r["date"][:4] for r in rows if r["date"] >= "2020"}):
        model = fit(r for r in rows if r["date"] < year)
        for r in rows:
            if not r["date"].startswith(year):
                continue
            band, part, scale = r["band"], r["phase"], r["typical"]
            factor = model.get((band,), model[()])
            r["pred"] = dict(copy=r["previous"], typical=scale, calibrated=scale*model[()],
                             lag=scale*factor, calendar=scale*model.get((band, part), factor))


def score(rows):
    """Mean absolute errors in USD/oz, and relative to the trailing median."""
    if not rows:
        return {}
    errors = {}
    for key in rows[0].get("pred", {}):
        delta = np.asarray([abs(r["width"]-r["pred"][key]) for r in rows])
        errors[key] = dict(mae=float(delta.mean()/100),
                           relative=float(np.mean(delta/[r["typical"] for r in rows])))
    return dict(n=len(rows), median_usd=median(r["width"] for r in rows)/100,
                median_ratio=median(r["ratio"] for r in rows),
                wide=sum(r["ratio"] >= 1.25 for r in rows),
                legs=sum(r["legs"] for r in rows), large=sum(r["large"] for r in rows),
                large_days=sum(r["large"] > 0 for r in rows),
                between=sum(1000 <= r["width"] <= 2000 for r in rows), errors=errors)


def summary(rows):
    return dict(all=score(rows),
                yesterday_10_20=score([r for r in rows if 1000 <= r["previous"] <= 2000]),
                continuous=score([r for r in rows if not r["gap"] and not r["previous_gap"]]),
                bands={b: score([r for r in rows if r["band"] == b])
                       for b in ("small", "normal", "large")},
                phases={p: score([r for r in rows if r["phase"] == p]) for p in (1, 2, 3)})


def probability_scores(rows):
    """Compare unconditional, prior-range and prior-range plus calendar forecasts."""
    history = defaultdict(list)
    losses = []
    for year in sorted({r["date"][:4] for r in rows}):
        batch = [r for r in rows if r["date"].startswith(year)]
        rates = {k: np.mean(v, axis=0) for k, v in history.items()}
        for r in batch:
            label = [int(r["ratio"] >= 1.25), int(r["large"] > 0)]
            keys = [(), (r["band"],), (r["band"], r["phase"])]
            if year >= "2020" and rates:
                p = rates[()]
                errors = []
                for k in keys:
                    p = rates.get(k, p)
                    errors.append((p-label)**2)
                losses.append(errors)
            for k in keys:
                history[k].append(label)
    if not losses:
        return {}
    wide, large = np.mean(losses, axis=0).T
    return dict(wide=wide.tolist(), large_day=large.tolist())


def main():
    index = quote_index()
    days = (get_day(d, index) for d in sorted(index) if "2016-10-01" <= d <= "2026-12-23")
    rows = list(observations(days))
    predict(rows)
    early = [r for r in rows if r["date"] < "2020"]
    main_rows = [r for r in rows if r["date"] >= "2020"]
    years = {y: summary([r for r in rows if r["date"].startswith(y)])
             for y in sorted({r["date"][:4] for r in rows})}
    # This same-year comparison is descriptive and never feeds the forecast.
    matched = sum(v["yesterday_10_20"].get("n", 0)*v["all"]["between"]/v["all"]["n"]
                  for y, v in years.items() if y >= "2020")
    print(save("range_memory", dict(early=summary(early), main=summary(main_rows),
                                    brier=probability_scores(rows),
                                    years=years, expected_same_year=matched, observations=rows)))
    print(len(early), len(main_rows), score(main_rows))


if __name__ == "__main__":
    main()
