"""Match opposite approaches to the identical closing Bid and Ask across UTC dates."""
from collections import Counter, defaultdict

from .m1_fixed_clock import write
from .m1_market import prefix
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_two_directions import step


FROZEN = "quote_arrivals_recent_frozen"
TIGHT = dict(clock=120, ratio=1.25)


def arrivals(day):
    """There must be a previous touch/cross, then a full excursion on one side."""
    q = day.q
    stop = min(day.cutoff-1, len(q.close))
    bids = q.close[:stop].tolist()
    clock = day.times.tolist()
    begin = 0
    for j in range(1, stop):
        if clock[j] != clock[j-1]+1:
            begin = j
        v = bids[j]
        if j-begin < 2 or v == bids[j-1] or clock[j+1] != clock[j]+1:
            continue
        side = 1 if bids[j-1] < v else -1
        extreme = j-1
        i = j-1
        while i >= begin and side*(v-bids[i]) > 0:
            if side*(bids[extreme]-bids[i]) > 0:
                extreme = i
            i -= 1
        if i < begin:
            continue
        unit = step(day, j)
        depth = abs(v-bids[extreme])
        if depth < unit:
            continue
        yield dict(day=day.date, j=j, stamp=q.stamps[j], bid=v, ask=v+int(q.spread[j]),
                   side=side, unit=unit, previous=q.stamps[i], extreme=q.stamps[extreme],
                   price=bids[extreme], depth=depth, bars=j-i, minute=clock[j])


def key(row, reverse=False):
    return row["day"][:4], row["bid"], row["ask"], row["side"]*(-1 if reverse else 1)


def discrepancy(a, b):
    return (abs(a["depth"]-b["depth"])/a["unit"] +
            abs(a["bars"]-b["bars"])/max(a["bars"], b["bars"]) +
            abs(a["minute"]-b["minute"])/120)


def comparable(a, b):
    return (abs(a["minute"]-b["minute"]) <= TIGHT["clock"]
            and max(a["depth"], b["depth"]) <= TIGHT["ratio"]*min(a["depth"], b["depth"]))


def select(days, tight=False):
    """First eligible match today. No later returns are needed to qualify it."""
    used, pool, pairs = set(), defaultdict(list), []
    counts = Counter()
    for d in sorted(days):
        pending = []
        for r in arrivals(days[d]):
            counts["scanned"] += 1
            candidates = [a for a in pool[key(r, True)] if a["day"] not in used
                          and (not tight or comparable(a, r))]
            if candidates:
                a = min(candidates, key=lambda x: (discrepancy(x, r), x["stamp"]))
                pairs.append(dict(earlier=a, later=r, distance=discrepancy(a, r)))
                used.update((a["day"], d))
                break
            pending.append(r)
        else:
            for r in pending:
                pool[key(r)].append(r)
    counts.update(pairs=len(pairs), unused=len(days)-len(used))
    return counts, pairs


def run(tight=False):
    days = sessions()
    counts, pairs = select(days, tight)
    samples = {}
    for p in sorted(pairs, key=lambda r: r["distance"]):
        for label in ("earlier", "later"):
            r = p[label]
            view = prefix(days[r["day"]], r["j"]+1)
            if not any(x == r for x in arrivals(view)):
                return None
        samples.setdefault(p["later"]["day"][:4], p)
    print(counts, samples)
    return write(FROZEN+("_tight" if tight else ""), dict(period=PERIOD, counts=counts,
                 pairs=pairs, examples=samples, limits=TIGHT if tight else None))


if __name__ == "__main__":
    print(run())
    print(run(tight=True))
