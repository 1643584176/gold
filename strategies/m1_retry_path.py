"""Frozen second entry after an original stop. All cash and prices in cents."""
from collections import Counter

import numpy as np

from .m1_baseline import opportunities
from .m1_box_reentry import filtered
from .m1_directional import changes
from .m1_execution import net, stop_distance, valid
from .m1_fixed_clock import read, write
from .m1_idle_swing import prepare
from .m1_market import FILES, get_day, prefix
from .m1_setup import box
from .m1_stop_pair import path


def turn(prices, side, unit):
    """From first occurrence of the worst post-stop close, excluding the stop bar."""
    oriented = side*np.asarray(prices, dtype=np.int64)
    start = int(oriented.argmin())
    leg = oriented[start:]-oriented[start]
    milestones = list(changes(leg.tolist(), unit))
    peak = int(leg.max())
    progress = int(leg[-1])
    length = int(np.abs(np.diff(leg)).sum())
    return dict(start=start, progress=progress, peak=peak, giveback=peak-progress,
                drawdown=int((np.maximum.accumulate(leg)-leg).max()),
                efficiency=progress/length if length else 0.,
                confirmed=bool(milestones), last_direction=milestones[-1][2] if milestones else 0,
                turns=len(milestones))


def state(day, entry, stopped, k, side, opposite, stop, unit):
    """Use completed bars strictly before the second entry, including for gap checks."""
    q = day.q
    # A prior touch remains known even if there is a later gap.
    extreme = (q.high[entry:k]+q.spread[entry-1:k-1] if side == 1 else q.low[entry:k])
    hits = np.flatnonzero(side*(extreme-opposite) >= 0)
    gaps = np.flatnonzero(np.diff(day.times[entry-1:k]) != 1)
    if gaps.size and (not hits.size or gaps[0] <= hits[0]):
        return dict(group="gap")
    if hits.size:
        return dict(group="touched", prior_touch=q.stamps[entry+int(hits[0])])
    close, spread = int(q.close[k-1]), int(q.spread[k-1])
    to_wall = side*(opposite-close-(spread if side == 1 else 0))
    to_stop = side*(close+(spread if side == -1 else 0)-stop)
    move = turn(q.close[stopped+1:k], side, unit)
    move["extreme"] = q.stamps[stopped+1+move["start"]]
    return dict(group="open", wall_distance=to_wall, stop_distance=to_stop, spread=spread, move=move)


def verify_slot(view, first, raw, k, side, stop):
    """Reconstruct the box, optional retest and optional delayed entry on closed bars."""
    event = box(view, first[4], 30)
    slot = filtered(view, first, raw, event) if event else None
    if not slot or slot[1] != side:
        return False
    i = slot[0]
    if i != k:
        delay = opportunities(view, i, side).get("race")
        if not delay or delay[0] != k:
            return False
    def regular_stop(index):
        price = int(view.q.close[index-1])
        spread = int(view.q.spread[index-1]) if side < 0 else 0
        return price+spread-side*stop_distance(price)
    if i == k:
        return stop == regular_stop(k)
    # A delayed retry retains the earlier line until that paper order stops.
    old = regular_stop(i)
    adverse = view.q.low[i:k] if side > 0 else view.q.high[i:k]+view.q.spread[i-1:k-1]
    invalid = np.any(side*(adverse-old) <= 0)
    mark = int(view.q.close[k-1])+(int(view.q.spread[k-1]) if side < 0 else 0)
    return stop == (regular_stop(k) if invalid or side*(mark-old) <= 0 else old)


def inspect(day, plan, pair):
    base = prepare(day, plan)
    if not base or not all(map(valid, base)):
        return None
    off = int(day.times[base[0][0]] < 360)
    regular = base[off:]
    first = regular[0]
    i, side, _, line, j = first[:5]
    q = day.q
    if (q.stamps[i] != pair["entry"] or j != pair["original_bar"] or j >= day.cutoff
            or net(first) >= 0 or sum(map(net, regular[1:])) != pair["retry_net"]):
        return None
    opposite = 2*int(q.close[i-1])+int(q.spread[i-1])-line
    unit = pair["levels"]["unit"]
    if opposite != pair["levels"]["inverse"]["stop"]:
        return None
    row = dict(date=day.date, side=side, first_entry=q.stamps[i], stopped=q.stamps[j],
               loss=-net(first), wall=opposite, unit=unit, group="no_retry", second=0, rest=0)
    if len(regular) == 1:
        return row if pair["retry"] is None else None
    retry = regular[1]
    k, direction, _, stop = retry[:4]
    if (side != direction or k <= j+1 or q.stamps[k] != pair["retry"]
            or day.times[k]-day.times[k-1] != 1):
        return None
    view = prefix(day, k)
    if not verify_slot(view, first, plan["base"][off], k, side, stop):
        return None
    args = i, j, k, side, opposite, stop, unit
    context = state(view, *args)
    if context != state(day, *args):
        return None
    second, rest = net(retry), sum(map(net, regular[1:]))
    row.update(context, signal=q.stamps[k-1], retry=q.stamps[k], stop=stop, second=second,
               rest=rest, third=len(regular) > 2, second_cover=second >= row["loss"],
               cover=rest >= row["loss"])
    if row["group"] == "open":
        outcome = path(day, k, side, dict(original=dict(stop=stop), inverse=dict(stop=opposite)))
        a, b = outcome["original_bar"], outcome["inverse_bar"]
        if a != retry[4] or b != pair["inverse_bar"] or pair["first"] != "original":
            return None
        cause = {"inverse": "wall", "original": "stop", "none": "cutoff"}.get(
            outcome["first"], outcome["first"])
        # At the signal only: assume unchanged bid and spread at entry and exit.
        # Two 10-cent slips and 20 cents of commission per ounce.
        required = (row["loss"]+19)//20+context["spread"]+40
        recovered = np.flatnonzero(retry[7] >= row["loss"])
        row.update(cause=cause, wall_bar=q.stamps[b] if b < day.cutoff else None,
                   second_exit=q.stamps[a], gap=outcome["gap"], required=required,
                   marked_cover=q.stamps[k+int(recovered[0])] if recovered.size else None,
                   wall_mark=int(retry[7][b-k]) if cause == "wall" else None)
    return row


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for period in ("early", "main"):
        pairs = read("stop_pair_"+period)
        plans = read("base_"+period+"_plans")
        if list(plans) != [r["date"] for r in pairs]:
            return None
        rows = []
        for pair in pairs:
            if pair["original_bar"] >= pair["cutoff"]:
                continue
            d = pair["date"]
            row = inspect(get_day(d, index["days"]), plans[d], pair)
            if not row:
                print("Second entry, prefix or outcome mismatch", d)
                return None
            rows.append(row)
        print(write("retry_path_"+period, rows), Counter(r["group"] for r in rows),
              Counter(r.get("cause") for r in rows), flush=True)
    return True


if __name__ == "__main__":
    print(run())
