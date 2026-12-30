"""Could a first contrarian actually leave flat before the second band crossing?"""
from multiprocessing import Pool

from .m1_bollinger import N
from .m1_bollinger_replay import replay
from .m1_clock_replay import PERIODS
from .m1_outer_edge import frozen, observe, window
from .m1_outer_replay import STOP, assemble, review


MODES = ("base", "trapped", "relapse", "both")


def endpoint(row):
    if "second" in row:
        return row["second"]["i"]
    if "middle" in row:
        return row["middle"]
    if row["route"] == "jump":
        return row["back"]["i"]
    return row["end"]-1


def trace(day, row, last):
    """Read only through last, inclusive. Keep a shadow lot alive after exit opportunities.

    A close can authorize an exit at the next open, even if a protective stop
    would hit later in that opening minute. Every amount is in cents for 20 oz.
    """
    i, s, q = row["first"]["i"], row["side"], day.q
    k = i+1
    if k > last:
        return dict(status="no_open")
    entry = int(q.op[k])+(int(q.spread[i]) if s > 0 else 0)+s*10
    stop = entry-s*STOP
    line = entry+s*30
    if s*(int(q.op[k])+(int(q.spread[i]) if s < 0 else 0)-stop) <= 0:
        return dict(status="invalid")
    total, var = window(q.close[i-N+1:i+1].tolist(), N-1)
    r = dict(entry=entry, stop=stop, line=line)
    previous = None
    for j in range(k, last+1):
        spread = int(q.spread[j-1]) if s < 0 else 0
        opening = int(q.op[j])+spread
        if previous is not None and previous >= 0:
            pnl = s*(opening-line)*20
            if "trial" not in r:
                r.update(trial=j, trial_net=pnl)
            if pnl >= 0 and "paid" not in r:
                r.update(paid=j, paid_net=pnl)
        worst = int(q.low[j]) if s > 0 else int(q.high[j])+spread
        if s*(worst-stop) <= 0:
            fill = opening if s*(opening-stop) <= 0 else stop
            r.update(hit=j, hit_net=s*(fill-line)*20)
            break
        bid = int(q.close[j])
        value = bid+(int(q.spread[j]) if s < 0 else 0)
        previous = s*(value-line)*20
        if "restored" not in r and frozen(bid, s, total, var) > 0:
            r.update(restored=j, restore_net=previous)
        if previous >= 0 and "quoted" not in r:
            r.update(quoted=j, quoted_net=previous)
        if "paid" in r and previous < 0 and "lost" not in r:
            r["lost"] = j
        if "best" not in r or previous > r["best"]:
            r.update(best=previous, best_i=j)
        if j == last:
            r["net"] = previous
    if "hit" in r:
        r["status"] = "paid_stop" if "paid" in r else "stopped"
    elif "paid" in r:
        r["status"] = "relapse" if previous < 0 else "recovered" if "lost" in r else "held"
    else:
        r["status"] = "quoted" if "quoted" in r else "trapped"
    return r


def choice(row, lot):
    """Hold location constant: old edge regained, still alive, underwater at recross."""
    if (row["route"] != "repeat" or not row["second"]["ever"] or
            "net" not in lot or lot["net"] >= 0):
        return None
    return "relapse" if "paid" in lot else "trapped"


def plans(day, base, distance):
    rows = observe(day)
    if rows is None or distance != STOP:
        return None
    signals = []
    for row in rows:
        if row["route"] != "repeat":
            continue
        lot = trace(day, row, endpoint(row))
        which = choice(row, lot)
        if which:
            signals.append((row, which, -row["side"]))
    return assemble(day, base, distance, MODES, signals)


def run_period(args):
    name = replay((*args, STOP), study="band_cost", modes=MODES, builder=plans)
    return name if name and review(name, MODES) else None


if __name__ == "__main__":
    with Pool(2) as pool:
        print(pool.map(run_period, PERIODS))
