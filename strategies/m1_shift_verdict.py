"""Manage an early entry only as the two frozen boundaries resolve on closed bars."""
from functools import partial
from collections import Counter

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, order, valid
from .m1_fixed_clock import read, write
from .m1_intraday_layers import SOURCE as FROZEN, attribution
from .m1_intraday_wave import trailing
from .m1_market import prefix
from .m1_recent import PERIOD
from .m1_shift_holding import occupancy, pairs
from .m1_shift_timing import NAME as PRIOR, checked, plan, signals


LABEL = "shift_verdict"
NAME = LABEL+"_recent_0_"
RULES = ("early", "withdraw", "replace", "cancel", "extend", "late_hold")
MODES = ("base", *RULES, *("solo_"+m for m in RULES))
CONTROLS = ("base", "early", "solo_early")


def decision(day, k, row, starts):
    """The first subsequent return replaces the observation before either price test."""
    for j in range(k, min(day.cutoff-1, len(day.q.close))):
        if day.times[j+1]-day.times[j] != 1:
            return "gap", None
        if j in starts:
            return "replaced", j+1
        price = int(day.q.close[j])
        if 2*price >= row["ceiling2"]:
            return ("agree" if row["side"] > 0 else "opposed"), j+1
        if price < row["floor"]:
            return ("agree" if row["side"] < 0 else "opposed"), j+1
    return "cutoff", None


def execute(day, k, _, *, evidence, rule):
    side, status, at = evidence[k]
    normal = trailing(day, k, side)
    if normal is None or rule == "early" or at is None or at > normal[4]:
        return normal
    if status == "agree" and rule == "extend":
        # Only a live position can stop trailing. The original broker stop stays in place.
        return order(day, k, side)
    if ((status == "opposed" and rule in ("withdraw", "cancel", "extend")) or
            (status == "replaced" and rule in ("replace", "cancel"))):
        return cut(normal, at)
    return normal


def hold(day, k, _, *, directions):
    trade = order(day, k, directions[k])
    return trade if valid(trade) else None


class Verdict:
    def __init__(self):
        self.source = read(FROZEN+"events")
        self.days = {}

    def __call__(self, day, base, distance):
        frozen = self.source[day.date]["events"]["frozen"]
        result = signals(day, frozen)
        if result is None:
            return None
        orders, events = result
        starts = {row["j"] for row in frozen.values()}
        evidence = {}
        for row in events.values():
            k = row["k"]
            state, at = decision(day, k, row, starts)
            if state != row["status"]:
                return None
            if at is not None:
                if decision(prefix(day, at), k, row, {i for i in starts if i < at}) != (state, at):
                    return None
                if "resolution" in row and day.q.stamps[at] != row["resolution"]:
                    return None
                row["action"] = day.q.stamps[at]
            evidence[k] = (row["side"], state, at)
        main, guards, plans = dict(base=base), dict(base=limited(day, base)), {}
        for m in MODES[1:]:
            policy = m.removeprefix("solo_")
            if policy == "late_hold":
                directions = orders["directional"]
                fill = partial(hold, directions=directions)
            else:
                directions = orders["early"]
                fill = partial(execute, evidence=evidence, rule=policy)
            result = plan(day, base, directions, m.startswith("solo_"), fill=fill)
            if result is None:
                return None
            main[m], guards[m], plans[m] = result
        self.days[day.date] = dict(events=events, plans=plans)
        return main, dict.fromkeys(MODES, {}), guards, {}, Counter()


def review(study):
    for suffix in ("trades", "books", "windows"):
        prior = read(PRIOR+suffix)
        if any(prior[k] != v for k, v in read(NAME+suffix).items() if k.split("-")[0] in CONTROLS):
            return None
    logs = read(NAME+"trades")
    prior_logs = read(PRIOR+"trades")
    audit = {}
    for m in MODES[1:]:
        fills = checked(logs[m], study.days, m)
        if not fills:
            return None
        solo = m.startswith("solo_")
        control = "solo_early" if solo else "early"
        late = m.removeprefix("solo_") == "late_hold"
        comparison = prior_logs["solo_directional" if solo else "directional"] if late else logs[control]
        matches = pairs(logs[m], comparison)
        actions = Counter()
        for stamp, t in fills.items():
            if late:
                continue
            row = study.days[stamp[:10]]["events"][stamp]
            if t["exit"] == row.get("action"):
                actions[row["status"]] += 1
        audit[m] = dict(actual=len(fills), eligible=sum(len(v["plans"][m]["eligible"]) for v in study.days.values()),
                        paired=matches, on_event=actions)
        if not solo:
            audit[m]["effects"] = attribution(m, study.days, logs)
            audit[m]["comparison"] = occupancy(logs, m, fills)
    write(NAME+"events", study.days)
    return write(NAME+"audit", audit)


def run():
    study = Verdict()
    if replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
        return review(study)
    return None


if __name__ == "__main__":
    print(run())
