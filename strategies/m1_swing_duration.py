"""Duration of price confirmations, with clock and ex-ante session controls. No orders."""
import json
from collections import Counter, defaultdict
from functools import lru_cache
from math import cos, log, log1p, sin, tau

import numpy as np

from .m1_ftmo_breaks import BreakCalendar, CALENDAR, MINUTE
from .m1_market import CUTOFF_MINUTE, ROOT, parse_start, save
from .m1_swing_bipower import predict
from .m1_swing_blend import fit, sigmoid
from .m1_swing_inside import REFERENCE


BASE = REFERENCE+("efficiency",)
SPEED = ("inverse_steps", "single")
PHASE = ("sin1", "cos1", "sin2", "cos2")
CLOCK = BASE+PHASE+("time_left",)
MODELS = {"base": BASE, "speed": BASE+SPEED, "phase": BASE+PHASE,
          "phase_speed": BASE+PHASE+SPEED, "clock": CLOCK, "full": CLOCK+SPEED,
          "history": CLOCK+("vol",), "history_speed": CLOCK+("vol",)+SPEED}
PAIRS = {"raw": ("base", "speed"), "after_phase": ("phase", "phase_speed"),
         "after_clock": ("clock", "full"), "after_history": ("history", "history_speed"),
         "phase": ("base", "phase"), "deadline": ("phase", "clock")}
TARGETS = ("resolved", "observed", "unresolved")


def stable_fit(x, y):
    """Retry nonconvergent Newton fits with backtracking on the same ridge objective."""
    beta = fit(x, y)
    if beta is not None:
        return beta
    beta = np.zeros(x.shape[1])
    beta[0] = log((y.sum()+.5)/(len(y)-y.sum()+.5))
    penalty = np.eye(len(beta))*20
    penalty[0, 0] = 0

    def loss(v):
        z = x@v
        return (np.logaddexp(0, z)-y*z).sum()+.5*v@penalty@v

    for _ in range(60):
        p = sigmoid(x@beta)
        gradient = x.T@(p-y)+penalty@beta
        curvature = x.T@((p*(1-p))[:, None]*x)+penalty
        step = np.linalg.solve(curvature, gradient)
        if np.max(np.abs(step)) < 1e-8:
            return beta-step
        current = loss(beta)
        for i in range(25):
            candidate = beta-step/(2**i)
            if loss(candidate) <= current+1e-11:
                beta = candidate
                break
        else:
            return None
    return None


@lru_cache(maxsize=4096)
def deadline(midnight, published):
    """First scheduled non-open minute. No quotes or announcements after the decision."""
    calendar = BreakCalendar(published)
    for minute in range(CUTOFF_MINUTE):
        if calendar.phase((midnight+minute*MINUTE).isoformat()) != "open":
            return minute
    return CUTOFF_MINUTE


def clock(bar, periods=CALENDAR.periods):
    # M1 bar timestamps denote the opening minute. At the next tick its close is known.
    now = parse_start(bar)+MINUTE
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    published = tuple(p for p in periods if p[0] <= now)
    cutoff = deadline(midnight, published)
    minute = now.hour*60+now.minute
    remaining = max(0, cutoff-minute)
    angle = tau*minute/1440
    return dict(cutoff=cutoff, remaining=remaining, time_left=log1p(remaining)/log1p(CUTOFF_MINUTE),
                sin1=sin(angle), cos1=cos(angle), sin2=sin(2*angle), cos2=cos(2*angle))


def labels(end):
    if end not in ("target", "reversal", "cutoff", "gap"):
        return None
    unknown = end in ("cutoff", "gap")
    return dict(resolved=None if unknown else end == "target",
                observed=end == "target", unresolved=unknown)


def prepare(frozen, streak):
    if len(frozen) != len(streak):
        return None
    rows = []
    for old, prior in zip(frozen, streak):
        bar = old["bar"]
        if rows and rows[-1]["bar"] >= bar:
            return None
        y = labels(old["end"])
        if not y or y["resolved"] != old["large"]:
            return None
        if any(old[k] != prior[k] for k in ("bar", "unit", "side", "end", "large")):
            return None
        steps = (parse_start(bar)-parse_start(old["pivot"]))//MINUTE
        f = old["features"]
        if (steps < 1 or steps != f["steps"] or 1/steps != f["inverse_steps"]
                or (steps == 1) != f["single"] or old["before"]/old["travel"] != f["efficiency"]
                or any(f[k] != prior["features"][k] for k in REFERENCE)):
            return None
        first = not rows or bar[:10] != rows[-1]["bar"][:10]
        if first != old["daily_first"]:
            return None
        features = {k: f[k] for k in BASE+SPEED}
        features.update(clock(bar), vol=prior["features"]["vol"])
        rows.append(dict(bar=bar, side=old["side"], steps=steps, daily_first=first,
                         end=old["end"], features=features, labels=y, predictions={}))
    return rows


def evaluate(rows, target, months, *, models=MODELS, pairs=PAIRS):
    """Same resampled months for each comparison. Preserve months with no eligible rows."""
    monthly = {m: np.zeros(1+len(models)) for m in months}
    for row in rows:
        y = row["labels"][target]
        if y is None:
            continue
        p = row["predictions"][target]
        a = monthly[row["bar"][:7]]
        a[0] += 1
        for i, name in enumerate(models, 1):
            a[i] += (p[name]-y)**2
    if not months:
        return {}
    matrix = np.array(list(monthly.values()))
    totals = matrix.sum(axis=0)
    if not totals[0]:
        return dict(n=0)
    scores = dict(zip(models, (totals[1:]/totals[0]).tolist()))
    years = defaultdict(lambda: np.zeros(len(totals)))
    for m, a in monthly.items():
        years[m[:4]] += a
    yearly = {y: dict(zip(models, (a[1:]/a[0]).tolist())) for y, a in years.items() if a[0]}
    n = len(months)
    draws = np.random.default_rng(20261229).multinomial(n, np.full(n, 1/n), size=10000)
    samples = draws@matrix
    samples = samples[samples[:, 0] > 0]
    resampled = dict(zip(models, (samples[:, 1:]/samples[:, :1]).T))
    changes = {}
    for key, (a, b) in pairs.items():
        delta = resampled[b]-resampled[a]
        changes[key] = dict(delta=scores[b]-scores[a],
                            interval=np.quantile(delta, [.025, .975]).tolist(),
                            improved=sum(s[b] < s[a] for s in yearly.values()))
    return dict(n=int(totals[0]), scores=scores, years=yearly, changes=changes)


def fit_sample(rows, refit=False, targets=TARGETS):
    current = [r for r in rows if r["bar"] >= "2020"]
    months = sorted({r["bar"][:7] for r in current})
    if not current:
        return None
    last = current[-1]["bar"][:4]
    subsets = {"all": current, "first": [r for r in current if r["daily_first"]],
               "up": [r for r in current if r["side"] == 1],
               "down": [r for r in current if r["side"] == -1],
               "prior": [r for r in current if r["bar"][:4] < last]}
    if not refit:
        subsets["multi"] = [r for r in current if r["steps"] > 1]
    out = {"coefficients": {}, "months": months}
    for target in targets:
        events = [dict(bar=r["bar"], features=r["features"], large=r["labels"][target], p={})
                  for r in rows]
        models = predict(events, MODELS, fitter=stable_fit)
        if not models:
            print("No annual estimates", target, "multi" if refit else "all")
            return None
        out["coefficients"][target] = models
        for row, event in zip(rows, events):
            row["predictions"][target] = event["p"]
        for name, part in subsets.items():
            calendar = months if name != "prior" else [m for m in months if m[:4] < last]
            out.setdefault(name, {})[target] = evaluate(part, target, calendar)
    return out


def describe(rows):
    steps, cutoffs = defaultdict(Counter), defaultdict(Counter)
    for r in rows:
        steps[r["steps"]][r["end"]] += 1
        cutoffs[r["features"]["cutoff"]][r["end"]] += 1
    return dict(counts=Counter(r["end"] for r in rows), steps=steps, cutoffs=cutoffs)


def main():
    frozen = json.loads((ROOT/"swing_bipower.json").read_text(encoding="utf-8"))["rows"]
    streak = json.loads((ROOT/"swing_streak.json").read_text(encoding="utf-8"))["rows"]
    rows = prepare(frozen, streak)
    if not rows:
        print("Frozen inputs disagree")
        return
    out = fit_sample(rows)
    multi = [dict(r, predictions={}) for r in rows if r["steps"] > 1]
    refit = fit_sample(multi, refit=True)
    if not out or not refit:
        print("Annual fit failed")
        return
    for row, old in zip(rows, frozen):
        p = row["predictions"]["resolved"]
        if p and (abs(p["base"]-old["p"]["efficiency"]) > 1e-10 or
                  abs(p["speed"]-old["p"]["control"]) > 1e-10):
            print("Prior forecast mismatch", row["bar"])
            return
    out.update(refit=refit, early=describe([r for r in rows if r["bar"] < "2020"]),
               current=describe([r for r in rows if r["bar"] >= "2020"]), rows=rows)
    print(save("swing_duration", out))


if __name__ == "__main__":
    main()
