"""Separate pre-exit instructions from a post-exit recovery of the lost executable price."""
from collections import Counter
from functools import partial

from .m1_accounts import limited
from .m1_bollinger_replay import COSTS, replay
from .m1_fixed_clock import read, write
from .m1_layer_departure import policy
from .m1_market import prefix
from .m1_profit_zone import NAME as SOURCE, Routes, trigger_for
from .m1_recent import PERIOD
from .m1_shift_timing import plan


LABEL = "reentry_gate"
NAME = LABEL+"_recent_0_"
RULES = ("first_apart", "first_reclaim", "weave_apart", "weave_cancel", "weave_reclaim")
MODES = ("base", *(p+x for p in ("", "solo_") for x in RULES))
CONTROLS = tuple(m for m in MODES if m == "base" or m.endswith("_apart"))


def signals(events):
    # Save the break's decision index even for an order that waits for a return.
    source = {e: {r[e]: (r["side"], r["band"]["width"], r["first"])
                  for r in events.values() if e in r} for e in ("first", "weave")}
    return {tag: source[tag.split("_")[0]] for tag in RULES}


def recovery(day, exit_at, k, side, level):
    """Use the last held side's closing bid/ask. No decision needs the pending open price."""
    if day.times[k]-day.times[exit_at] != k-exit_at:
        return "gap", None
    for j in range(exit_at, k):
        price = int(day.q.close[j])+(int(day.q.spread[j]) if side < 0 else 0)
        if side*(price-level) >= 0:
            return "recovered", j+1
    return "below", None


def decision(day, prev, k, current, trigger, rule):
    """Only an actual prior exit under the protection rule arms a restriction."""
    start, side, entry, _, end = prev[:5]
    if not trigger or end != trigger["at"] or current[0] != side or k <= end:
        return None
    # Unstressed entry and marks are paired. Extra cost cancels when converting to a quote.
    level = entry+side*(trigger["boundary"]+30)
    status, at = recovery(day, end, k, side, level)
    pending = current[2] <= end
    reject = status != "gap" and (pending if rule == "cancel" else status == "below")
    return dict(start=start, side=side, end=end, first=current[2], order=k, pending=pending,
                level=level, status=status, recovered=at, reject=reject)


class Reentries(Routes):
    def controlled(self, day, base, inputs, m, cost, *, allow=None):
        """Remove only the first veto, then rebuild all orders it could have displaced."""
        rule = policy(m).split("_")[1]
        remaining = {i: pair[:2] for i, pair in inputs.items()}
        fill = partial(self.execute, inputs=remaining, rule="apart", cost=cost)
        original = None
        blocked = {}
        while True:
            result = plan(day, base, remaining, m.startswith("solo_"), fill=fill)
            if result is None:
                return None
            full, reduced, info = result
            if original is None:
                # Defensive and micro days never have a second eligible extra order.
                original = reduced, info["reduced"], info["eligible"]
            if rule == "apart":
                return result
            added = set(info["added"])
            forced = set(info["postponed"]) | set(info["lost"])
            checks = {}
            for prev, nxt in zip(full, full[1:]):
                i, end, k = prev[0], prev[4], nxt[0]
                stamps = day.q.stamps
                if stamps[i] not in added or stamps[k] not in added or stamps[end] in forced:
                    continue
                side, width = remaining[i]
                _, decisions = self.cache[i, side, width]
                trigger = trigger_for("apart", width, cost, decisions)
                row = decision(day, prev, k, inputs[k], trigger, rule)
                if row is None:
                    continue
                if decision(prefix(day, k), prev[:5], k, inputs[k], trigger, rule) != row:
                    return None
                checks[stamps[k]] = row
                if row["reject"] and k != allow:
                    blocked[stamps[k]] = row
                    del remaining[k]
                    break
            else:
                reduced, info["reduced"], info["eligible"] = original
                info["checks"] = dict(sorted((blocked | checks).items()))
                return full, reduced, info

    def __call__(self, day, base, paths, modes):
        self.begin(day)
        full, reduced, details = dict(base=base), dict(base=limited(day, base)), {}
        self.cost_checks = {}
        for m in modes[1:]:
            for c in self.costs:
                row = self.controlled(day, base, paths[policy(m)], m, c)
                if row is None:
                    return None
                key = (m, c) if c else m
                full[key], reduced[key], plan_info = row
                if not c:
                    details[m] = plan_info
                elif "checks" in plan_info:
                    self.cost_checks[f"{m}_{c}"] = plan_info["checks"]
        return details, (full, dict.fromkeys(modes, {}), reduced, {}, Counter())


class Study:
    def __init__(self):
        self.source = read(SOURCE+"events")
        self.routes = Reentries(COSTS)
        self.days = {}

    def __call__(self, day, base, distance):
        old = self.source[day.date]
        events = old["events"]
        result = self.routes(day, base, signals(events), MODES)
        if result is None:
            return None
        details, schedules = result
        if any(details[m] != old["plans"][m] for m in CONTROLS[1:]):
            return None
        self.days[day.date] = dict(events=events, plans=details, protection=self.routes.evidence(),
                                   cost_checks=self.routes.cost_checks)
        return schedules


def run():
    study = Study()
    if not replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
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
