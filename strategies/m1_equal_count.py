"""Compare recent concentrations before and outside the break on equal minutes."""
from . import m1_outside_count as counts
from .m1_market import prefix
from .m1_outside_count import CONTROLS, GROUPS, MODES, RULES, SOURCE, comparison, signals
from .m1_prior_excursion import band


LABEL = "equal_count"
NAME = LABEL+"_recent_0_"


def balance(day, row):
    """Use the last n closes of each segment. Never move the original breakout level."""
    if row["state"] not in (*GROUPS, "equal"):
        return row
    i, end = row["i"], row["k"]-1
    n = min(row["history"], row["duration"])
    if n < 2 or n > i or n > end-i or end >= len(day.q.close):
        return None
    p, w = day.q.close, row["width"]
    old, new = band(p[i-n:i], w), band(p[end-n:end], w)
    state = comparison(old["count"], new["count"]) if old and new else "unresolved"
    return dict(row, state=state, unbalanced=row["state"], size=n, prior=old, outside=new)


def classify(day, events):
    rows = counts.classify(day, events)
    if rows is None:
        return None
    for stamp, row in rows.items():
        result = balance(day, row)
        if result is None or ("size" in result and balance(prefix(day, row["k"]), row) != result):
            return None
        rows[stamp] = result
    return rows


def run():
    return counts.run_study(LABEL, classify)


if __name__ == "__main__":
    print(run())
