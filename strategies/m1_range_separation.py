"""Price-range separation, event coverage and first passage. No trade selection or exits."""
from collections import Counter
from random import Random

from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_pass_capacity import TARGET, unlimited
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_ten_capacity_audit import COSTS, evaluate
from .m1_weave_capacity import NAME as SOURCE, backward, mask, quotes


NAME = "range_separation_recent"
REPEATS = 8


def events(day, start=0):
    """Inside bars leave the anchor unchanged. Only closed ranges establish separation."""
    q, times = day.q, day.times
    anchors = []
    for j in range(start, min(len(q.close), day.cutoff-1)):
        if j > start and times[j] != times[j-1]+1:
            anchors.clear()
        if anchors and q.low[j] >= q.low[anchors[-1]] and q.high[j] <= q.high[anchors[-1]]:
            continue
        if len(anchors) == 2 and times[j+1] == times[j]+1:
            i, middle = anchors
            up = q.low[j] > q.high[i]+q.spread[i]+40
            down = q.high[j]+q.spread[j]+40 < q.low[i]
            if up or down:
                side = 1 if up else -1
                distance = side*int(q.close[j]-q.close[i])
                yield i, middle, j+1, side, distance
        anchors = anchors[-1:]+[j]


def passage(day, k, distance):
    """Symmetric movement of the bid. End at a gap or the last pre-liquidation close."""
    anchor = int(day.q.op[k])
    for j in range(k, day.cutoff):
        if day.times[j] != day.times[j-1]+1:
            return j-1, 0
        delta = int(day.q.close[j])-anchor
        if abs(delta) >= distance:
            return j, 1 if delta > 0 else -1
    return day.cutoff-1, 0


def describe(records):
    """Permute signs within the day at the same retained times, holding outcomes fixed."""
    n = len(records)
    positive = sum(s > 0 for s, direction in records)
    up = sum(direction > 0 for s, direction in records)
    down = sum(direction < 0 for s, direction in records)
    expected = (positive*up+(n-positive)*down)/n if n else 0
    return Counter(events=n, resolved=up+down, same=sum(s == d for s, d in records),
                   shuffled=expected)


def observations(day, signals):
    all_rows, separate, log = [], [], []
    last = -1
    for event in signals:
        i, middle, k, side, dist = event
        if dist <= 0 or list(events(prefix(day, k), start=i)) != [event]:
            return None
        end, outcome = passage(day, k, dist)
        independent = k > last
        if independent:
            separate.append((side, outcome))
            last = end
        all_rows.append((side, outcome))
        log.append([*event, end, outcome, independent])
    return log, describe(all_rows), describe(separate)


def bounds(day, signals):
    # Uniform times are a retrospective placebo, preserving count and sign order.
    valid = [k for k in range(3, day.cutoff) if day.times[k]-day.times[k-3] == 3]
    pairs = [(k, s) for _, _, k, s, _ in signals]
    if not {k for k, _ in pairs} <= set(valid):
        return None
    entries = dict(follow=pairs, fade=[(k, -s) for k, s in pairs])
    for seed in range(REPEATS):
        rng = Random(f"{day.date}/{seed}")
        times = sorted(rng.sample(valid, len(pairs)))
        entries[f"random{seed}"] = [(k, s) for k, (_, s) in zip(times, pairs, strict=True)]
    row = {}
    for cost in COSTS:
        ask, bid = quotes(day, cost)
        a, b = ask.tolist(), bid.tolist()
        for key, items in entries.items():
            if cost and key.startswith("random"):
                continue
            allowed = mask(day.cutoff, items)
            if allowed is None:
                return None
            value = unlimited(ask, bid, allowed)
            if value != backward(a, b, allowed):
                return None
            row[f"{key}_{cost}"] = 20*value
    return row


def run():
    days, ref = sessions(), read(SOURCE)
    if not days or tuple(ref["period"]) != PERIOD or list(days) != list(ref["days"]):
        return None
    counts = {y: {"all": Counter(), "separate": Counter()} for y in ("2025", "2026")}
    rows, evidence = {}, {}
    for d, day in days.items():
        signals = list(events(day))
        observed, daily = observations(day, signals), bounds(day, signals)
        if observed is None or daily is None:
            print("Check event", d)
            return None
        if any(v > ref["days"][d]["open_"+k.split("_")[-1]] for k, v in daily.items()):
            return None
        evidence[d], full, separate = observed
        counts[d[:4]]["all"].update(full)
        counts[d[:4]]["separate"].update(separate)
        rows[d] = daily
    print(counts, flush=True)
    hard = [t for t in ref["timeouts"] if t["extra"]]
    results = {}
    for key in rows[PERIOD[2]]:
        result = evaluate(rows, PERIOD[2], key)
        if result is None:
            return None
        # These fixed historical dates may overlap across studies. No new account score.
        totals = {t["start"][:10]: sum(v[key] for d, v in rows.items()
                                       if t["start"][:10] <= d <= t["end"][:10]) for t in hard}
        result["hard"] = totals
        offsets = result["bound"]["offsets"]
        print(key, offsets[0]["wins"], offsets[0]["ended"], min(v["rate"] for v in offsets),
              sum(v < TARGET for v in totals.values()), min(totals.values()), flush=True)
        results[key] = result
    return write(NAME, dict(period=PERIOD, counts=counts, evidence=evidence, days=rows, results=results))


if __name__ == "__main__":
    print(run())
