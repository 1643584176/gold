"""Measure recovery of previously crossed levels at a turn, without classifying future turns."""
from collections import Counter, defaultdict

from .m1_chain_context import Context
from .m1_chain_review import mark
from .m1_fixed_clock import read, write
from .m1_level_chain import collect
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


class Reclaims(Context):
    def __init__(self):
        super().__init__()
        self.lines = []

    def advance(self, bid, spread, stamp):
        previous = self.leg
        origin = self.low if previous == -1 else self.high
        r = super().advance(bid, spread, stamp)
        if previous != self.leg:
            if r and r["kind"] == "early" and len(self.lines) >= 2:
                side = self.leg
                value = bid if side > 0 else -bid-spread
                regained = sum(value > side*line for line in self.lines)
                r["recovery"] = dict(lines=self.lines, taken=regained,
                                     change=side*(bid-origin[0]), pivot=origin[0],
                                     group="none" if not regained else
                                     "full" if regained == len(self.lines) else "part")
            self.lines = []
        if self.count > len(self.lines):
            self.lines.append(self.leg*self.furthest)
        return r


def pair(records):
    """Match comparable turns on information available when each is observed."""
    matched = {}
    for low, high in (("none", "part"), ("part", "full"), ("none", "full")):
        slots = defaultdict(lambda: ([], []))
        pairs = []
        for r in records:
            x, y = r["context"], r["recovery"]
            if y["group"] not in (low, high):
                continue
            k = (r["signal"][:4], r["side"], x["major"], x["incoming"],
                 x["room"]//x["width"], 4*y["change"]//x["width"])
            g = int(y["group"] == high)
            a = slots[k]
            if a[1-g]:
                s = a[1-g].pop()
                pairs.append([s, r["signal"]] if g else [r["signal"], s])
            else:
                a[g].append(r["signal"])
        matched[low+"_"+high] = pairs
    return matched


def run():
    days = sessions()
    signals = collect(days, Reclaims)
    base = read("chain_incoming_recent_signals")
    src = read("chain_timing_recent_paths")
    if not signals or any(tuple(o["period"]) != PERIOD for o in (base, src)):
        return None
    records = []
    for d, rows in signals.items():
        if [{k: v for k, v in r.items() if k != "recovery"} for r in rows] != base["days"][d]:
            return None
        for r in rows:
            if r["kind"] == "early" and (r["context"]["incoming"] or 0) >= 2:
                if len(r["recovery"]["lines"]) != r["context"]["incoming"]:
                    return None
                records.append(r)
    pairs = pair(records)
    paths = {v["signal"]: v for v in src["cases"]}
    clocks = {d: {s: j for j, s in enumerate(day.q.stamps)} for d, day in days.items()}
    sums, outcomes = defaultdict(Counter), {}
    for r in records:
        stamp = r["signal"]
        d, g = stamp[:10], r["recovery"]["group"]
        p, day = paths[stamp], days[d]
        totals = sums[g]
        totals["signals"] += 1
        totals[p["status"]] += 1
        if p["status"] == "gap":
            continue
        a, b = mark(day.q, r["next_index"], clocks[d][p["exit"]], r["side"])
        if a-b != 2*p["early"]:
            return None
        totals["gross2"] += a
        totals["cost2"] += b
        totals["net"] += p["early"]
        outcomes[stamp] = dict(gross2=a, cost2=b, net=p["early"], crossed=p["observed"])
    stats = {}
    for name, rows in pairs.items():
        clean = [(a, b) for a, b in rows if a in outcomes and b in outcomes]
        stats[name] = [dict(count=len(col), net=sum(outcomes[s]["net"] for s in col),
                            cross=sum(outcomes[s]["crossed"] for s in col)) for col in zip(*clean)]
    print(len(records), dict(sums), stats)
    return write("reclaimed_lines_recent", dict(period=PERIOD, records=records, outcomes=outcomes,
                                                 pairs=pairs, totals=sums, matched=stats))


if __name__ == "__main__":
    print(run())
