"""Hindsight capacity of choosing a whole regular session's direction at its first order."""
from collections import Counter

from .m1_clock_replay import PERIODS
from .m1_execution import net
from .m1_fixed_clock import load, read, write
from .m1_idle_swing import prepare
from .m1_market import parse_start
from .m1_return_ceiling import ceiling
from .m1_reverse_signals import opposite


def potential(seq):
    """Upper bound before the first target check, even if losing legs were skipped."""
    bank = mark = 0
    for trade in seq:
        mark = max(mark, bank+int(trade[7].max(initial=0)))
        bank += max(0, net(trade))
    return bank, max(bank, mark)


def run(*, pairs_only=False):
    index = read("quote_index")["days"]
    for period, _, start, end in PERIODS:
        plans = read("base_"+period+"_plans")
        records, bounds, counts, pairs = [], [], Counter(), {}
        for d, day in load(index, start, end).items():
            base = prepare(day, plans[d])
            n = int(day.times[base[0][0]] < 360)
            inverse = opposite(day, base[n:], counts)
            if not inverse or inverse[0][0] != base[n][0]:
                print("Missing regular signal", d)
                return
            # Decisions do not affect the existing early order, defense or micro orders.
            other = base[:n]+inverse
            pairs[d] = dict(entry=day.q.stamps[base[n][0]], side=base[n][1],
                            original=sum(map(net, base[n:])), inverse=sum(map(net, inverse)))
            if pairs_only:
                continue
            records.append((day, parse_start(d), base, other))
            bounds.append(tuple(map(max, zip(potential(base), potential(other)))))
        if pairs.keys() != plans.keys():
            print("Incomplete sessions", period)
            return
        write("direction_pairs_"+period, pairs)
        if pairs_only:
            continue
        result = ceiling(records, parse_start(start), potential=bounds)
        if not result:
            print("Unverified", period)
            return
        for row in result["offsets"]:
            row["flipped"] = row.pop("exits")
        result["counts"] = counts
        print(period, result["windows"], [(r["passed"], len(r["flipped"]))
                                         for r in result["offsets"]], flush=True)
        write("direction_ceiling_"+period, result)
        del records


if __name__ == "__main__":
    import sys
    run(pairs_only="--pairs-only" in sys.argv[1:])
