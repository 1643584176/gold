"""Second trade after a stop: net move versus the difference of squared up/down moves."""
import numpy as np

from .m1_box_reentry import regular, tails
from .m1_execution import annotated, net
from .m1_idle_swing import sessions
from .m1_market import prefix, save
from .m1_post_stop import earlier, stopped
from .m1_recover31 import replay, report
from .m1_window_ceiling import disjoint, opportunity, rolling


MODES = ("base", "drift", "squares")


def moves(day, j):
    """Use the first 30 completed minutes after j. Units are cents and cents squared."""
    end = j+31
    if end > min(day.cutoff, len(day.q.close)) or np.any(np.diff(day.times[j:end]) != 1):
        return None
    delta = np.diff(day.q.close[j+1:end], prepend=int(day.q.op[j+1]))
    return int(delta.sum()), int((delta*np.abs(delta)).sum())


def alternatives(day, base, info, choices):
    plans = dict.fromkeys(choices, base)
    off = int(day.times[base[0][0]] < 360)
    first = base[off]
    if not stopped(day, first):
        return plans
    j = first[4]
    info["stop"] = day.q.stamps[j]
    if len(base) == off+1:
        info["skip"] = "no_second"
        return plans
    second = base[off+1]
    k, side = second[:2]
    if k <= j+30:
        info["skip"] = "not_ready"
        return plans
    values = moves(day, j)
    if values is None:
        info["skip"] = "incomplete"
        return plans
    if moves(prefix(day, j+31), j) != values:
        return None
    drift, squares = values
    info.update(entry=day.q.stamps[k], original=side, drift=drift, squares=squares)
    if drift*squares >= 0:
        info["skip"] = "no_conflict"
        return plans
    changed = "drift" if drift*side < 0 else "squares"
    trade = regular(day, (k, -side))
    if trade is None:
        print("Invalid reversed stop", day.date)
        return None
    rebuilt = tails(day, first, trade)
    if not rebuilt or any(a[4] >= b[0] for a, b in zip(rebuilt, rebuilt[1:])):
        return None
    plans[changed] = base[:off+1]+rebuilt
    info.update(changed=changed, before=annotated(day, base[off+1:]),
                after=annotated(day, rebuilt), second_delta=net(trade)-net(second),
                later_delta=sum(map(net, rebuilt[1:]))-sum(map(net, base[off+2:])))
    return plans


def main():
    summary = {}
    for name, start, records in (("imbalance_early", "2017-01-01", earlier()),
                                 ("imbalance", "2020-01-01", sessions())):
        if not replay(records, name, start, modes=MODES, variants=alternatives):
            print("Replay failed", name)
            return
        summary[name] = report(name, MODES)
    print(save("imbalance_summary", summary), flush=True)
    windows = rolling(modes=MODES, planner=alternatives)
    if not windows:
        print("Window replay failed")
        return
    print(save("imbalance_windows", windows))
    for mode, rows in windows.items():
        print(mode, opportunity(rows)[:3])
    wins = [a for rows in windows.values() for a in rows if a[2] == "target_reached"]
    print("Combined disjoint", len(disjoint(wins)))


if __name__ == "__main__":
    main()
