"""At the first return, test the closes outside the original price concentration."""
from collections import Counter

import numpy as np

from .m1_bollinger_replay import COSTS, replay
from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_prior_excursion import band
from .m1_profit_zone import Routes
from .m1_recent import PERIOD
from .m1_reentry_gate import NAME as SOURCE
from .m1_reentry_gate_review import outside_state


LABEL = "outside_profile"
NAME = LABEL+"_recent_0_"
GROUPS = ("separate", "overlap")
RULES = {"weave_apart": None, **{"skip_"+g+"_apart": g for g in GROUPS}}
MODES = ("base", *(p+m for p in ("", "solo_") for m in RULES))
CONTROLS = ("base", "weave_apart", "solo_weave_apart")


def observe(day, i, k, side, original):
    """i is the breakout bar. k is the pending open following the first return."""
    p = day.q.close
    lo, hi, width = (original[x] for x in ("lower", "upper", "width"))
    if (i < 0 or k <= i+1 or k > len(p) or side not in (-1, 1) or width <= 0 or hi <= lo
            or day.times[k]-day.times[i] != k-i or not lo <= p[k-1] < hi):
        return None
    outside = p[i:k-1]
    if np.any((outside >= lo) & (outside < hi)):
        return None
    edge = hi if side > 0 else lo-1
    excess = side*(int(p[i])-edge)
    if excess < 0:
        return None
    depth = side*(edge-int(p[k-1]))-1
    return dict(state=outside_state(outside, original, side), side=side, k=k, i=i,
                width=width, span=hi-lo, duration=k-i-1, excess=excess, depth=depth,
                new=band(outside, width), price=int(p[k-1]))


def classify(day, events):
    """Direct instructions never depend on whether a return will occur later."""
    rows = {}
    for event in events.values():
        if "weave" not in event:
            continue
        k, side, b = event["weave"], event["side"], event["band"]
        stamp = day.q.stamps[k]
        if stamp in rows or stamp != event["opens"]["weave"] or k >= day.cutoff:
            return None
        if event["first"] == k:
            rows[stamp] = dict(state="direct", k=k, side=side, width=b["width"])
            continue
        args = event["first"]-1, k, side, b
        row = observe(day, *args)
        if (row is None or k != event["pullback"] or row["excess"] != event["excess"]
                or observe(prefix(day, k), *args) != row):
            return None
        rows[stamp] = row
    return rows


def signals(rows, rules=RULES):
    return {mode: {r["k"]: (r["side"], r["width"]) for r in rows.values()
                   if r["state"] != skip} for mode, skip in rules.items()}


class Study:
    def __init__(self, classify_rows=classify, rules=RULES, modes=MODES):
        self.classify_rows, self.rules, self.modes = classify_rows, rules, modes
        self.source = read(SOURCE+"events")
        self.routes = Routes(COSTS)
        self.days = {}

    def __call__(self, day, base, distance):
        prior = self.source[day.date]
        rows = self.classify_rows(day, prior["events"])
        if rows is None:
            return None
        result = self.routes(day, base, signals(rows, self.rules), self.modes)
        if result is None:
            return None
        details, paths = result
        if any(details[m] != prior["plans"][m] for m in CONTROLS[1:]):
            return None
        self.days[day.date] = dict(events=rows, plans=details, protection=self.routes.evidence())
        return paths


def run():
    study = Study()
    if not replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
        return None
    coverage = Counter(r["state"] for day in study.days.values() for r in day["events"].values())
    del coverage["direct"]
    if coverage != read(SOURCE+"diagnostics")["return_coverage"]["signals"]:
        return None
    for suffix in ("books", "trades", "summary", "windows"):
        old = read(SOURCE+suffix)
        if any(v != old[k] for k, v in read(NAME+suffix).items() if k.partition("-")[0] in CONTROLS):
            return None
    if any(v["skipped"] for v in read(NAME+"summary").values()):
        return None
    return write(NAME+"events", study.days)


if __name__ == "__main__":
    print(run())
