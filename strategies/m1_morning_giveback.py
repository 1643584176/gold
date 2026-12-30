"""Test the fixed 1R / 0.5R exit on frozen morning orders only. Money in cents."""
import numpy as np

from .m1_execution import costlier, cut, net
from .m1_idle_swing import sessions
from .m1_market import prefix, save
from .m1_post_stop import earlier
from .m1_recover31 import replay, report
from .m1_window_ceiling import disjoint, opportunity, rolling


MODES = ("base", "giveback", "omit")


def trigger(marks, risk):
    """Indices of the first qualifying close and the first subsequent retracement."""
    armed = np.flatnonzero(marks >= risk)
    if not armed.size:
        return None, None
    a = int(armed[0])
    retraced = np.flatnonzero(2*marks[a+1:] <= risk)
    return a, a+1+int(retraced[0]) if retraced.size else None


def protect(day, trade, extra, detail):
    # Cost affects both the planned loss and close marks. Return an unpriced plan
    # so the account engine can apply the additional charge exactly once.
    k, side, entry, stop, end, _, _, marks = costlier(trade, extra) if extra else trade
    risk = (side*(entry-stop)+10)*20+400
    armed, signal = trigger(marks, risk)
    detail.update(risk=risk, armed=day.q.stamps[k+armed] if armed is not None else None)
    if signal is None:
        return trade
    j = k+signal+1
    if j > end:
        return None
    # Recreate the decision from closed quotes alone, without the execution bar.
    q = prefix(day, j).q
    price = q.close[k:]+(q.spread[k:] if side < 0 else 0)
    if trigger((side*(price-entry)-10)*20-400, risk) != (armed, signal):
        return None
    detail.update(signal=q.stamps[-1], exit=day.q.stamps[j])
    # An open exit wins over an intrabar stop later in the same minute.
    return cut(trade, j)


def alternatives(day, base, info, choices):
    plans = dict.fromkeys(choices, base)
    first = base[0]
    if day.times[first[0]] >= 360:
        return plans
    if len(base) < 2 or first[4] >= base[1][0] or first[4] > min(day.cutoff, day.times.searchsorted(345)):
        return None
    plans["omit"] = base[1:]
    info.update(entry=day.q.stamps[first[0]], side=first[1], original_exit=day.q.stamps[first[4]],
                original_pnl=net(first), costs={})
    for extra in (0, 20, 40):
        detail = {}
        early = protect(day, first, extra, detail)
        if early is None:
            return None
        info["costs"][extra] = detail
        detail["pnl"] = net(early)-20*extra
        key = ("giveback", extra) if extra else "giveback"
        plans[key] = (early, *base[1:]) if early is not first else base
    return plans


def main():
    summaries = {}
    for name, start, records in (("giveback_early", "2017-01-01", earlier()),
                                 ("giveback", "2020-01-01", sessions())):
        if not replay(records, name, start, modes=MODES, variants=alternatives):
            print("Replay failed", name)
            return
        summaries[name] = report(name, MODES)
    print(save("giveback_summary", summaries), flush=True)
    windows = rolling(modes=MODES, planner=alternatives)
    if not windows:
        print("Window replay failed")
        return
    print(save("giveback_windows", windows))
    for mode, rows in windows.items():
        print(mode, opportunity(rows)[:3])
    wins = [a for rows in windows.values() for a in rows if a[2] == "target_reached"]
    print("Combined disjoint", len(disjoint(wins)))


if __name__ == "__main__":
    main()
