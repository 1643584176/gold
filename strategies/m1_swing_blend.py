"""Annual forecasts of price-defined swing extensions. Never filter by an indicator."""
import json
from collections import defaultdict
from math import log, tanh

import numpy as np

from .m1_market import ROOT, save
from .m1_swing_context import LEVELS


STRUCTURE = ("side", "drive", "depth")
JOINT = STRUCTURE + ("h1", "h4", "vol", "near382", "near500", "near618")
MODELS = {"structure": STRUCTURE, "h1_fit": ("side", "h1"), "blend": JOINT,
          "interactions": JOINT + ("h1_h4", "h1_vol", "h1_depth", "h1_fib")}


def features(event, prior):
    """All inputs are available at confirmation. Missing context contributes zero."""
    h1, h4 = (s or 0 for s in event["alignment"])
    vol = 0.0
    if prior and prior.get("previous") and prior.get("previous_ref"):
        vol = tanh(log(prior["previous"]/prior["previous_ref"]))
    drive = depth = 0.0
    near = [0.0]*3
    pattern = event.get("pattern")
    if pattern and min(pattern["drive"], pattern["pullback"]) > 0:
        ratio = pattern["pullback"]/pattern["drive"]
        drive = tanh(log(pattern["drive"]/event["unit"]))
        depth = tanh(log(ratio))
        # A reference has its strongest effect at the level, fading continuously.
        near = [max(0., 1-abs(1000*ratio-level)/60) for level in LEVELS]
    return dict(side=event["side"], drive=drive, depth=depth, h1=h1, h4=h4, vol=vol,
                near382=near[0], near500=near[1], near618=near[2],
                h1_h4=h1*h4, h1_vol=h1*vol, h1_depth=h1*depth,
                h1_fib=h1*(near[0]+near[2]))


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z, -35, 35)))


def fit(x, y):
    """Fixed ridge penalty on bounded predictors, with a free intercept."""
    beta = np.zeros(x.shape[1])
    beta[0] = log((y.sum()+.5)/(len(y)-y.sum()+.5))
    penalty = np.eye(len(beta))*20
    penalty[0, 0] = 0
    for _ in range(25):
        p = sigmoid(x@beta)
        curvature = x.T@((p*(1-p))[:, None]*x)+penalty
        step = np.linalg.solve(curvature, x.T@(y-p)-penalty@beta)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            return beta
    return None


def reference(side, h1, y, train, test):
    """Reproduce the prior side-only and H1 estimates on exactly the same windows."""
    base = np.empty(len(test))
    average = np.empty(len(test))
    for s in (-1, 1):
        # Keep the original H1 reference's training population for direct comparison.
        group = train & (side == s) & (h1 != 0)
        rate = y[group].mean() if group.any() else y[train].mean()
        for sign in (-1, 0, 1):
            match = (side[test] == s) & (h1[test] == sign)
            sub = group & (h1 == sign)
            base[match] = rate
            average[match] = (y[sub].sum()+20*rate)/(sub.sum()+20) if sign else rate
    return base, average


def forecast(events, daily):
    year = np.array([int(r["date"][:4]) for r in events])
    y = np.array([r["large"] for r in events], dtype=float)
    x = [features(r, daily.get(r["date"])) for r in events]
    cols = {key: np.array([r[key] for r in x]) for key in x[0]}
    estimates, parameters = [], {}
    for yr in sorted(set(year[year >= 2020].tolist())):
        train = (year < yr) & np.isfinite(y)
        test = np.flatnonzero(year == yr)
        if len(np.unique(y[train])) < 2:
            return None
        base, h1 = reference(cols["side"], cols["h1"], y, train, test)
        predictions = dict(side=base, h1=h1)
        params = parameters[yr] = {}
        for name, keys in MODELS.items():
            matrix = np.column_stack([np.ones(len(x))]+[cols[k] for k in keys])
            beta = fit(matrix[train], y[train])
            if beta is None:
                print("Fit did not converge", yr, name)
                return None
            params[name] = dict(zip(("intercept", *keys), beta.tolist()))
            predictions[name] = sigmoid(matrix[test]@beta)
            if name == "interactions":
                # Training quantiles describe the scores, never entry conditions.
                cut = np.quantile(sigmoid(matrix[train]@beta), [.2, .8])
        params["interaction_quantiles"] = cut.tolist()
        for j, i in enumerate(test):
            p = {name: float(v[j]) for name, v in predictions.items()}
            estimates.append(dict(bar=events[i]["bar"], large=events[i]["large"],
                                  features=x[i], p=p, band=int(np.searchsorted(cut, p["interactions"]))))
    return estimates, parameters


def report(rows):
    valid = [r for r in rows if r["large"] is not None]
    if not valid:
        return dict(n=0, unknown=len(rows))
    y = np.array([r["large"] for r in valid], dtype=float)
    stats = {}
    for name in valid[0]["p"]:
        p = np.array([r["p"][name] for r in valid])
        stats[name] = dict(brier=float(np.mean((p-y)**2)), mean=float(p.mean()))
    return dict(n=len(valid), unknown=len(rows)-len(valid), hits=int(y.sum()), models=stats)


def intervals(rows):
    """Paired Brier score changes versus H1, resampling whole calendar months."""
    months = defaultdict(lambda: np.zeros(1+len(MODELS)))
    for r in rows:
        if r["large"] is None:
            continue
        p, y = r["p"], r["large"]
        months[r["bar"][:7]] += [1]+[(p[k]-y)**2-(p["h1"]-y)**2 for k in MODELS]
    n = len(months)
    draws = np.random.default_rng(20261229).multinomial(n, np.full(n, 1/n), size=10000)
    sums = draws@np.array(list(months.values()))
    return {name: np.quantile(sums[:, j]/sums[:, 0], [.025, .975]).tolist()
            for j, name in enumerate(MODELS, 1)}


def main():
    inputs = []
    for name in ("swing_context", "range_memory"):
        path = ROOT/(name+".json")
        if not path.exists():
            print("Run python -B -X utf8 -m strategies.m1_"+name, "first")
            return
        inputs.append(json.loads(path.read_text(encoding="utf-8"))["observations"])
    events, days = inputs
    daily = {r["date"]: r for r in days}
    if not events or any(a["bar"] >= b["bar"] for a, b in zip(events, events[1:])) or any(
            r["date"] in daily and r["unit"] != daily[r["date"]]["unit"] for r in events):
        print("Incompatible swing and range histories")
        return
    result = forecast(events, daily)
    if not result:
        return
    rows, params = result
    years = {yr: report([r for r in rows if r["bar"].startswith(str(yr))]) for yr in params}
    bands = [report([r for r in rows if r["band"] == n]) for n in range(3)]
    print(save("swing_blend", dict(overall=report(rows), years=years, bands=bands,
                                  intervals=intervals(rows), parameters=params, rows=rows)))
    print(report(rows))


if __name__ == "__main__":
    main()
