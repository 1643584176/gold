"""Switch between immediate and confirmed entries using two completed daily ranges."""
from collections import Counter, deque

from .m1_bollinger_replay import replay
from .m1_fixed_clock import read, write
from .m1_intraday_layers import attribution
from .m1_layer_ascent import compare, routes
from .m1_layer_departure import NAME as PRIOR, SOURCE, observe
from .m1_layer_shift import region
from .m1_market import get_day, prefix
from .m1_recent import PERIOD
from .m1_shift_timing import checked
from .m1_two_directions import step


LABEL = "session_regime"
NAME = LABEL+"_recent_0_"
RULES = ("now_hold", "first_hold", "switch_hold")
MODES = ("base", *RULES, *("solo_"+m for m in RULES))


def completed(day):
    """Freeze each past session at the last usable close, without the liquidation bar."""
    return region(day, 0, day.cutoff, step(day, day.cutoff-1))


def motion(old, new):
    if new["lower"] >= old["upper"]:
        return 1
    if new["upper"] <= old["lower"]:
        return -1
    return 0


def state(history, current, side):
    if len(history) != 2 or current is None or any(x is None for x in history):
        return "missing"
    first = motion(history[0], history[1])
    second = motion(history[1], current)
    if first == 0 or first != second:
        return "mixed"
    return "aligned" if first == side else "opposed"


def choose(day, history, events, orders):
    """Once selected, the immediate route consumes the event even if no fill is possible."""
    selected = dict(orders["live"])
    rows = {}
    for stamp, row in events.items():
        k, side = row["k"], row["side"]
        if k not in orders["inside"]:
            continue
        snap = prefix(day, k)
        band = region(snap, 0, k-1, step(snap, k-1))
        if not band or band != row["band"] or not band["lower"] <= snap.q.close[-1] < band["upper"]:
            return None
        label = state(history, band, side)
        action = dict(k=k, state=label, band=band, immediate=label == "aligned")
        if label == "aligned":
            selected[k] = side
            action["entry"] = stamp
        elif row["status"] in ("forward", "opposed"):
            at = row["at"]
            if at in selected or at not in orders["leave"] or at <= k:
                return None
            selected[at] = orders["leave"][at]
            action["entry"] = day.q.stamps[at]
        rows[stamp] = action
    return selected, rows


class Switch:
    def __init__(self):
        self.source = read(SOURCE+"events")
        self.days = {}
        idx = read("quote_index")["days"]
        self.recent = deque(((d, completed(get_day(d, idx)))
                             for d in read("base_recent_scope")["warmup"][-2:]), maxlen=2)

    def __call__(self, day, base, distance):
        result = observe(day, self.source[day.date]["events"])
        if result is None or not self.recent[0][0] < self.recent[1][0] < day.date:
            return None
        orders, events = result
        switched = choose(day, [v for _, v in self.recent], events, orders)
        if switched is None:
            return None
        orders["switch"], rows = switched
        built = routes(day, base, orders, MODES)
        if built is None:
            return None
        plans, paths = built
        self.days[day.date] = dict(history=dict(self.recent), events=rows, plans=plans)
        self.recent.append((day.date, completed(day)))
        return paths


def review(study):
    results = {}
    for suffix in ("trades", "windows", "books"):
        data = results[suffix] = read(NAME+suffix)
        controls = read(PRIOR+suffix)
        if any(v != controls[k] for k, v in data.items() if "switch" not in k):
            return None
    logs = results["trades"]
    audit = {}
    for m in MODES[1:]:
        actual = checked(logs[m], study.days, m)
        if not actual:
            return None
        row = audit[m] = dict(actual=len(actual),
                              eligible=sum(len(x["plans"][m]["eligible"]) for x in study.days.values()))
        if not m.startswith("solo_"):
            row["effects"] = attribution(m, study.days, logs)
        if "switch" not in m:
            continue
        for rule in ("first", "now"):
            delta = compare(results["books"], results["windows"], m.replace("switch", rule), m)
            if delta is None:
                return None
            row["vs_"+rule] = delta
        row["states"] = Counter(r["state"] for x in study.days.values() for r in x["events"].values())
        row["filled"] = {k: actual[k]["pnl"] for x in study.days.values()
                         for k, r in x["events"].items() if r["immediate"] and k in actual}
    write(NAME+"events", study.days)
    return write(NAME+"audit", audit)


def run():
    study = Switch()
    if replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
        return review(study)
    return None


if __name__ == "__main__":
    print(run())
