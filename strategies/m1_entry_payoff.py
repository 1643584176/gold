"""Out-of-year estimates of downside, capped profit and excess profit before initial entry."""
from collections import defaultdict, deque
from math import log, tanh
from statistics import median

import numpy as np

from .m1_directional import changes, threshold
from .m1_execution import net, valid
from .m1_hold_value import read
from .m1_idle_swing import SOURCE, prepare
from .m1_market import get_day, prefix, quote_index, save
from .m1_setup import span
from .m1_swing_context import completed
from .m1_swing_duration import evaluate


PRICE = ("price", "volatility", "previous")
MODELS = {"mean": (), "price": PRICE, "full": PRICE+("pivots", "high", "low", "h1", "h4")}
PAIRS = {"scale": ("mean", "price"), "structure": ("price", "full"), "total": ("mean", "full")}
PARTS = ("loss", "capped", "excess")
TARGETS = PARTS+("net", "absolute")


def components(cash, risk):
    """Cents of plan P&L divided by the actual initial stop cost. Labels only."""
    value = cash/risk
    return dict(loss=max(0., -value), capped=max(0., min(1., value)),
                excess=max(0., value-1.), net=value, absolute=abs(value))


def first_touch(stamps, regular, risk):
    """Descriptive outcome only. A retry first has to cover the earlier realized loss."""
    settled = 0
    for n, trade in enumerate(regular, 1):
        hits = np.flatnonzero(trade[7] >= risk-settled)
        if hits.size:
            return dict(leg=n, bar=stamps[trade[0]+int(hits[0])])
        settled += net(trade)
    return None


def structure(close, times, unit, side):
    """Last four price-confirmed pivots in the current uninterrupted run."""
    breaks = np.flatnonzero(np.diff(times) != 1)
    path = close[int(breaks[-1])+1:] if breaks.size else close
    points = deque(maxlen=4)
    for i, _, direction in changes(path, unit):
        points.append((int(path[i]), direction))
    if len(points) < 4:
        return dict(pivots=0, high=0, low=0)
    # An upward confirmation validates a low, a downward confirmation a high.
    def shift(direction):
        a, b = [v for v, sign in points if sign == direction]
        return side*int(np.sign(b-a))
    return dict(pivots=1, high=shift(-1), low=shift(1))


def features(day, k, side, past, history):
    """Use the close immediately before entry and completed UTC buckets only."""
    price = int(day.q.close[k-1])
    recent = list(history)[-20:]
    state = dict(price=log(price/100000), volatility=log(10*sum(recent)/price),
                 previous=tanh(log(recent[-1]/median(list(history)[:-1]))))
    state.update(structure(day.q.close[:k], day.times[:k], threshold(recent), side))
    for width, key in ((60, "h1"), (240, "h4")):
        values, _ = completed(day.times[:len(day.q.close)], day.q.close, width, past[width])
        if not values[k-1]:
            return None
        state[key] = side*int(np.sign(20*price-int(values[k-1])))
    return state


def observation(day, base, past, history, fills):
    regular = base[int(day.times[base[0][0]] < 360):]
    k, d, price, stop = regular[0][:4]
    if (any(not valid(t) for t in regular) or any(a[4] >= b[0] for a, b in zip(base, base[1:]))
            or len(history) != 21 or day.times[k]-day.times[k-1] != 1):
        return None
    x = features(day, k, d, past, history)
    if not x or features(prefix(day, k), k, d, past, history) != x:
        return None
    risk = (d*(price-stop)+30)*20
    cash = sum(map(net, regular))
    if risk <= 0:
        return None
    actual = [t for t in fills if t["ounces"] == 20 and t["entry"][11:16] >= "06:00"]
    if len(actual) > len(regular):
        return None
    for t, tr in zip(actual, regular):
        if (t["entry"], t["side"], t["price"], t["stop"]) != (
                day.q.stamps[tr[0]], tr[1], tr[2], tr[3]):
            return None
    live = sum(t["pnl"] for t in actual) if actual else None
    return dict(bar=day.q.stamps[k-1], entry=day.q.stamps[k], side=d, features=x,
                risk=risk, cash=cash, legs=len(regular), labels=components(cash, risk),
                touch=first_touch(day.q.stamps, regular, risk),
                actual=live, actual_legs=len(actual), micro=any(t["ounces"] == 1 for t in fills))


def collect():
    plans = {**read("swing_competing_early_plans"), **read(SOURCE.stem)}
    fills = defaultdict(list)
    for tag in ("reverse_signals_early", "reverse_signals"):
        for t in read(tag+"_trades")["base"]:
            fills[t["entry"][:10]].append(t)
    index = quote_index()
    past, history = {60: [], 240: []}, deque(maxlen=21)
    rows = []
    last = max(plans)
    for date in sorted(index):
        if not "2016-10-01" <= date <= last:
            continue
        day = get_day(date, index)
        if date in plans:
            base = prepare(day, plans[date])
            row = observation(day, base, past, history, fills[date]) if base else None
            if not row:
                print("Order or features differ", date)
                return None
            rows.append(row)
        for width in past:
            _, past[width] = completed(day.times, day.q.close, width, past[width])
        if 0 < day.cutoff < len(day.times):
            history.append(span(day))
    return rows if [r["entry"][:10] for r in rows] == sorted(plans) else None


def forecast(rows):
    """Expanding annual fits. Use the same fixed ridge penalty as m1_hold_value."""
    years = np.array([int(r["bar"][:4]) for r in rows])
    target = np.array([[r["labels"][p] for p in PARTS] for r in rows])
    fits = {}
    for r in rows:
        r["predictions"] = {p: {} for p in TARGETS}
    for year in sorted(set(years[years >= 2020].tolist())):
        train, test = years < year, np.flatnonzero(years == year)
        if not train.any():
            return None
        fits[year] = dict(n=int(train.sum()))
        for name, keys in MODELS.items():
            x = np.array([[1., *(r["features"][key] for key in keys)] for r in rows])
            penalty = 20*np.eye(x.shape[1])
            penalty[0, 0] = 0
            beta = np.linalg.solve(x[train].T@x[train]+penalty, x[train].T@target[train])
            fits[year][name] = beta.tolist()
            parts = np.maximum(0., x[test]@beta)
            parts[:, 1] = np.minimum(parts[:, 1], 1.)
            values = np.column_stack((parts, parts[:, 1]+parts[:, 2]-parts[:, 0], parts.sum(axis=1)))
            for i, pred in zip(test, values):
                for key, v in zip(TARGETS, pred, strict=True):
                    rows[i]["predictions"][key][name] = float(v)
    return fits


def upper_fifth(scores):
    """Fractional inclusion at ties. The annual ranks are diagnostic, never an entry rule."""
    n = len(scores)
    edge = sorted(scores, reverse=True)[(n-1)//5]
    above = sum(v > edge for v in scores)
    share = (n/5-above)/sum(v == edge for v in scores)
    return np.array([1. if v > edge else share if v == edge else 0. for v in scores])


def capture(rows, signal, model):
    """Hold cohort size equal within each year, including the constant-score control."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["bar"][:4]].append(row)
    weights, values, yearly = [], [], {}
    for year, group in groups.items():
        w = upper_fifth([r["predictions"][signal][model] for r in group])
        v = np.array([[r["cash"] > r["risk"], r["cash"] < -r["risk"],
                       r["labels"]["excess"], r["labels"]["loss"], r["labels"]["net"]]
                      for r in group], dtype=float)
        yearly[year] = float(w@v[:, 4]/w.sum()-v[:, 4].mean())
        weights.extend(w)
        values.extend(v)
    weights, values = np.asarray(weights), np.asarray(values)
    totals, selected = values.sum(axis=0), weights@values
    shares = np.divide(selected[:4], totals[:4], out=np.zeros(4), where=totals[:4] > 0)
    return dict(winners=float(shares[0]), losers=float(shares[1]), excess=float(shares[2]),
                loss=float(shares[3]), net_mean=float(selected[4]/weights.sum()), yearly=yearly)


def separation(rows, model):
    """Within a year, does a big winner outrank a big loser? Ties get half credit."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["bar"][:4]].append(r)
    annual = {}
    credit = pairs = 0
    rng = np.random.default_rng(20261229)
    scores, counts = np.zeros((2, 10000))
    for year, members in groups.items():
        winners = [r for r in members if r["cash"] > r["risk"]]
        losers = [r for r in members if r["cash"] < -r["risk"]]
        if not winners or not losers:
            continue
        gaps = np.subtract.outer([r["predictions"]["net"][model] for r in winners],
                                 [r["predictions"]["net"][model] for r in losers])
        credits = (gaps > 0)+.5*(gaps == 0)
        points = float(credits.sum())
        annual[year] = points/gaps.size
        pairs += gaps.size
        credit += points
        # Resample whole months within years. Pair counts are not independent trials.
        months = sorted({r["bar"][:7] for r in members})
        n = len(months)
        draws = rng.multinomial(n, np.full(n, 1/n), size=len(scores))
        w = np.eye(n)[[months.index(r["bar"][:7]) for r in winners]]
        loss = np.eye(n)[[months.index(r["bar"][:7]) for r in losers]]
        scores += ((draws @ (w.T @ credits @ loss))*draws).sum(axis=1)
        counts += (draws @ w.sum(axis=0))*(draws @ loss.sum(axis=0))
    ok = counts > 0
    interval = np.quantile(scores[ok]/counts[ok], [.025, .975]).tolist() if ok.any() else None
    return dict(auc=credit/pairs if pairs else None, annual=annual, interval=interval)


def panel(rows):
    months = sorted({r["bar"][:7] for r in rows})
    scores = {p: evaluate(rows, p, months, models=MODELS, pairs=PAIRS) for p in TARGETS}
    ranks = {key: {name: capture(rows, key, name) for name in MODELS}
             for key in ("net", "excess", "loss", "absolute")}
    return dict(scores=scores, ranks=ranks, n=len(rows),
                separation={name: separation(rows, name) for name in MODELS},
                profitable=sum(r["cash"] > r["risk"] for r in rows),
                downside=sum(r["cash"] < -r["risk"] for r in rows),
                net=sum(r["cash"] for r in rows))


def summarize(rows):
    traded = [r for r in rows if r["actual"] is not None]
    reached = [r for r in rows if r["touch"]]
    return dict(days=len(rows), planned=sum(r["cash"] for r in rows),
                reached=len(reached), kept=sum(r["cash"] > r["risk"] for r in reached),
                lost=sum(r["cash"] < 0 for r in reached),
                over=sum(r["cash"] > r["risk"] for r in rows), traded=len(traded),
                actual=sum(r["actual"] for r in traded),
                actual_over=sum(r["actual"] > r["risk"] for r in traded),
                both_over=sum(min(r["actual"], r["cash"]) > r["risk"] for r in traded),
                different=sum(r["actual"] != r["cash"] for r in traded),
                micro=sum(r["micro"] for r in rows))


def study(rows):
    fits = forecast(rows)
    if not fits:
        return None
    current = [r for r in rows if r["bar"] >= "2020"]
    early = [r for r in rows if r["bar"] < "2020"]
    results, excluded = {}, {}
    for name, sample in (("all", current), ("before_2025", [r for r in current if r["bar"] < "2025"])):
        results[name] = panel(sample)
        # Fixed past forecasts. Never remove a training observation using later outcomes.
        best = sorted(sample, key=lambda r: -r["cash"])[:5]
        excluded[name] = [r["bar"] for r in best]
        results[name+"_trim"] = panel([r for r in sample if r["bar"] not in excluded[name]])
    matched = [dict(r, cash=r["actual"], labels=components(r["actual"], r["risk"]))
               for r in current if r["actual"] is not None]
    results["actual"] = panel(matched)
    return dict(rows=rows, features=MODELS, fits=fits, results=results, excluded=excluded,
                sample=summarize(current), early=summarize(early))


if __name__ == "__main__":
    records = collect()
    if records:
        result = study(records)
        if result:
            print(result["sample"], result["early"])
            print(save("entry_payoff", result))
