"""Manage a live original trade when an inside signal first leaves against it."""
from collections import Counter

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, net, order, valid
from .m1_fixed_clock import read, write
from .m1_intraday_vacancy import delayed
from .m1_layer_ascent import compare
from .m1_layer_departure import NAME as PRIOR, SOURCE, observe
from .m1_market import prefix
from .m1_recent import PERIOD
from .m1_shift_timing import checked


LABEL = "departure_reentry"
NAME = LABEL+"_recent_0_"
GATES = ("underwater", "profitable")
RULES = ("close", "restore", "reverse", "either", *GATES)
CANDIDATES = (*RULES, *("plain_"+m for m in RULES))
MODES = ("base", "first_hold", *CANDIDATES)


def retest(day, k, band, side, starts, regular):
    """After closing at k, require a later close inside and then the first close outside."""
    back = None
    for j in range(k, min(day.cutoff-1, len(day.q.close))):
        if day.times[j]-day.times[j-1] != 1 or day.times[j+1]-day.times[j] != 1:
            return "gap", back, j+1
        if j+1 == regular or j+1 in starts:
            return "cancel", back, j+1
        price = int(day.q.close[j])
        if band["lower"] <= price < band["upper"]:
            if back is None:
                back = j
        elif back is not None:
            direction = 1 if price >= band["upper"] else -1
            return ("restore" if side == direction else "reverse"), back, j+1
    return ("cutoff" if day.cutoff < len(day.q.close) else "pending"), back, None


def evidence(day, base, saved):
    result = observe(day, saved)
    if result is None:
        return None
    orders, records = result
    starts = {r["k"] for r in records.values()}
    regular = limited(day, base)[0][0]
    trials = {}
    for stamp, row in records.items():
        if row["status"] != "opposed":
            continue
        k, side, band = row["at"], row["side"], row["band"]
        state, back, at = retest(day, k, band, side, starts, regular)
        for end in (back+1 if back is not None else None, at if state != "gap" else None):
            if end is None:
                continue
            short = retest(prefix(day, end), k, band, side,
                           {v for v in starts if v <= end}, regular if regular <= end else None)
            if short[1] != back or (end == at and short != (state, back, at)):
                return None
        trials[k] = dict(signal=stamp, side=side, band=band, outcome=state, back=back, at=at)
    return orders["first"], trials


def active(trade, k, side):
    """An opening stop or a scheduled liquidation already has priority at this open."""
    i, direction, _, stop, end, price, market = trade[:7]
    if direction != side or not i < k <= end:
        return False
    return k < end or (price != int(market[k]) and side*(int(market[k])-stop) > 0)


def schedule(day, base, orders, trials, mode, *, omit=None, cost=0):
    """Process original signals, conflicts and optional entries once in time order."""
    plain = mode.startswith("plain_")
    rule = mode.removeprefix("plain_")
    extras = {} if plain else orders
    originals = {t[0]: t for t in base}
    first = limited(day, base)[0][0]
    stamps = day.q.stamps
    seq, decisions, retry, seen = [], {}, {}, set()
    added, postponed, lost, cancelled = [], [], [], []
    optional = blocked = False
    agenda = set(originals) | set(extras) | set(trials)
    agenda.update(x["at"] for x in trials.values() if x["outcome"] in ("restore", "reverse"))
    for k in sorted(agenda):
        if k in originals and blocked:
            cancelled.append(stamps[k])
        elif k in originals:
            t = originals[k]
            if optional and seq[-1][4] >= k:
                seq[-1] = cut(seq[-1], k)
                previous = t
                t = delayed(day, previous[:4])
                if t is None:
                    lost.append(stamps[k])
                    blocked = k >= first
                elif t[4:6] != previous[4:6]:
                    return None
                else:
                    postponed.append(stamps[k])
            optional = False
            if t is not None:
                seq.append(t)
        row = trials.get(k)
        if (row and seq and not optional and seq[-1][0] not in seen
                and active(seq[-1], k, row["side"])):
            tr = seq[-1]
            seen.add(tr[0])
            # Use the last closed minute's liquidatable value, before the next open.
            mark = int(tr[7][k-1-tr[0]])-20*cost
            allowed = (rule != "first_hold" and (rule != "underwater" or mark < 0)
                       and (rule != "profitable" or mark >= 0))
            if allowed and stamps[k] != omit:
                seq[-1] = cut(tr, k)
                blocked = tr[0] >= first
                action = decisions[stamps[k]] = dict(original=stamps[tr[0]], signal=row["signal"], mark=mark,
                                                     outcome=row["outcome"], previous_exit=stamps[tr[4]],
                                                     previous_net=net(tr), close_net=net(seq[-1]))
                if row["outcome"] in ("restore", "reverse") and rule in ("either", row["outcome"]):
                    at = row["at"]
                    if at <= k or at in retry or at in extras:
                        return None
                    retry[at] = row["side"] if row["outcome"] == "restore" else -row["side"]
                    action["requested"] = stamps[at]
        if k not in extras and k not in retry:
            continue
        if seq and seq[-1][4] >= k:
            continue
        t = order(day, k, retry.get(k, extras.get(k)))
        if valid(t):
            seq.append(t)
            optional = True
            added.append(stamps[k])
    if any(t[4] >= u[0] for t, u in zip(seq, seq[1:])):
        return None
    def records(trades):
        return {stamps[t[0]]: [*t[1:4], stamps[t[4]]] for t in trades}
    details = dict(full=records(seq), reduced=records(limited(day, base)), added=added,
                   postponed=postponed, lost=lost, cancelled=cancelled, actions=decisions)
    return tuple(seq), details


class Reentry:
    def __init__(self):
        self.source = read(SOURCE+"events")
        self.days = {}

    def __call__(self, day, base, distance):
        observed = evidence(day, base, self.source[day.date]["events"])
        if observed is None:
            return None
        orders, trials = observed
        paths, plans = dict(base=base), {}
        for m in MODES[1:]:
            result = schedule(day, base, orders, trials, m)
            if result is None:
                return None
            paths[m], plans[m] = result
        changed = {}
        if trials:
            for m in CANDIDATES:
                if m.removeprefix("plain_") not in GATES:
                    continue
                for cost in (20, 40):
                    other = schedule(day, base, orders, trials, m, cost=cost)
                    if other is None:
                        return None
                    if other[1]["full"] != plans[m]["full"]:
                        paths[m, cost] = other[0]
                        changed[f"{m}-{cost}"] = other[1]
        self.days[day.date] = dict(trials={day.q.stamps[k]: v for k, v in trials.items()},
                                   plans=plans, cost_changes=changed)
        return paths, dict.fromkeys(MODES, {}), dict.fromkeys(MODES, limited(day, base)), {}, Counter()


def attribution(mode, logs, days, fills):
    reference = "base" if mode.startswith("plain_") else "first_hold"
    before = {t["entry"]: t for t in logs[reference] if t["ounces"] == 20}
    after = {t["entry"]: t for t in logs[mode] if t["ounces"] == 20}
    actions = {}
    for info in days.values():
        plan = info["plans"][mode]
        for stamp, action in plan["actions"].items():
            start = action["original"]
            trade = after.get(start)
            entered = fills.get(action.get("requested"))
            if not trade or trade["exit"] != stamp or trade["pnl"] != action["close_net"]:
                if entered:
                    return None
                continue
            result = actions[stamp] = dict(action)
            old = before.get(start)
            if old and all(trade[a] == old[a] for a in ("side", "price", "stop")):
                result.update(before=old["pnl"], change=trade["pnl"]-old["pnl"])
            if entered:
                result.update(reentry_net=entered["pnl"], reentry_exit=entered["exit"])
    delta = sum(t["pnl"] for t in logs[mode])-sum(t["pnl"] for t in logs[reference])
    direct = sum(x.get("change", 0) for x in actions.values())
    reopened = sum(x.get("reentry_net", 0) for x in actions.values())
    return dict(reference=reference, actions=actions, direct=direct, reopened=reopened,
                other=delta-direct-reopened, delta=delta)


def review(study):
    result = {}
    for suffix in ("trades", "books", "windows"):
        data = result[suffix] = read(NAME+suffix)
        previous = read(PRIOR+suffix)
        if any(v != previous[k] for k, v in data.items() if k.partition("-")[0] == "first_hold"):
            return None
    logs = result["trades"]
    audit = {}
    for m in MODES[1:]:
        actual = checked(logs[m], study.days, m)
        if actual is None:
            return None
        if m == "first_hold":
            continue
        row = audit[m] = attribution(m, logs, study.days, actual)
        if not row or not row["actions"]:
            return None
        row["vs_control"] = compare(result["books"], result["windows"], row["reference"], m)
        if row["vs_control"] is None:
            return None
    write(NAME+"events", study.days)
    return write(NAME+"audit", audit)


def run():
    study = Reentry()
    if replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
        return review(study)
    return None


if __name__ == "__main__":
    print(run())
