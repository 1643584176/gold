"""Compare the maximum number of closes in equal-width bands before and after a break."""
from collections import Counter

import numpy as np

from . import m1_outside_profile as profile
from .m1_bollinger_replay import replay
from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_prior_excursion import band
from .m1_recent import PERIOD


LABEL = "outside_count"
NAME = LABEL+"_recent_0_"
SOURCE = profile.SOURCE
GROUPS = ("more", "less")
RULES = {"weave_apart": None, **{"skip_"+g+"_apart": g for g in GROUPS}}
MODES = ("base", *(p+m for p in ("", "solo_") for m in RULES))
CONTROLS = profile.CONTROLS


def comparison(before, after):
    return "more" if after > before else "less" if after < before else "equal"


def count_at(day, row, original):
    """Count only the contiguous history before the breakout. Exclude the return bar."""
    i, k, width = row["i"], row["k"], row["width"]
    if i < 2 or k <= i+1 or k > len(day.q.close) or day.times[k]-day.times[i] != k-i:
        return None
    gaps = np.flatnonzero(np.diff(day.times[:i+1]) != 1)
    start = int(gaps[-1])+1 if len(gaps) else 0
    old = band(day.q.close[start:i], width)
    new = band(day.q.close[i:k-1], width)
    if old is None or old != original or new != row["new"]:
        return None
    state = row["state"]
    if state in profile.GROUPS:
        if new is None:
            return None
        state = comparison(old["count"], new["count"])
    return dict(row, state=state, geometry=row["state"], history=i-start, before=old["count"])


def classify(day, events):
    rows = profile.classify(day, events)
    if rows is None:
        return None
    origins = {r["opens"]["weave"]: r["band"] for r in events.values() if "weave" in r}
    for stamp, row in rows.items():
        if row["state"] == "direct":
            continue
        frozen = origins[stamp]
        result = count_at(day, row, frozen)
        if result is None or result != count_at(prefix(day, row["k"]), row, frozen):
            return None
        rows[stamp] = result
    return rows


def signals(rows):
    return profile.signals(rows, RULES)


def run_study(label, classify_rows):
    name = label+"_recent_0_"
    study = profile.Study(classify_rows, RULES, MODES)
    if not replay((*PERIOD, 0), study=label, modes=MODES, builder=study):
        return None
    coverage = read(profile.NAME+"support")["signals"]
    for g, expected in coverage.items():
        counts = Counter(r.get("unbalanced", r["state"]) for day in study.days.values()
                         for r in day["events"].values() if r.get("geometry") == g)
        if counts != expected:
            return None
    for suffix in ("books", "trades", "summary", "windows"):
        old = read(profile.NAME+suffix)
        if any(v != old[k] for k, v in read(name+suffix).items() if k.partition("-")[0] in CONTROLS):
            return None
    if any(v["skipped"] for v in read(name+"summary").values()):
        return None
    return write(name+"events", study.days)


def run():
    return run_study(LABEL, classify)


if __name__ == "__main__":
    print(run())
