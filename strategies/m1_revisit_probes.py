"""Price diagnostics for two rebounds without first returning to a broken level."""
from collections import Counter

import numpy as np

from .m1_cost_turns import signals
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day, prefix
from .m1_stop_pair_scores import intervals


def rebounds(day, row, moves):
    """Mirror resistance into support. End the observation on any intervening recovery."""
    q, times = day.q, day.times
    side, price, start = row["side"], row["price"], row["probe"]
    if start and times[start] != times[start-1]+1:
        return []
    turns = []
    lowest = 0
    for j in range(start, min(day.cutoff, len(q.close))):
        if j > start and times[j] != times[j-1]+1:
            break
        dist = side*(int(q.close[j])-price)
        if turns and moves.get(j) == -side:
            # Start measuring the second trough only after the first bounce rolls over.
            lowest = 0
        if j > start and moves.get(j) == side and lowest < 0:
            # A rebound is known only at this close, never at its retrospective extreme.
            turns.append(dict(bar=j, trough=lowest, rebound=dist))
            if len(turns) == 2:
                break
            lowest = 0
        if dist >= 0 and (j > start or dist > 0):
            break
        lowest = min(lowest, dist)
    return turns


def outcome(day, row, j):
    """First symmetric close relative to the next available continuous opening quote."""
    k = j+1
    move = row["side"]*(day.q.close[k:day.cutoff]-int(day.q.op[k]))
    hits = np.flatnonzero(np.abs(move) >= row["scale"])
    end = k+int(hits[0]) if hits.size else day.cutoff
    if day.times[end]-day.times[k] != end-k:
        return "gap"
    if not hits.size:
        return "none"
    return "back" if move[end-k] > 0 else "further"


def analyze(rows):
    result = {}
    for label in ("first_outside", "second", "held", "lower", "regained", "below"):
        subset = [r for r in rows if label in r["groups"]]
        hits = Counter(r["outcome"] for r in subset)
        resolved = hits["back"]+hits["further"]
        record = result[label] = dict(n=len(subset), outcomes=hits)
        if resolved:
            flags = np.array([[r["outcome"] == "back", r["outcome"] in ("back", "further")]
                              for r in subset], dtype=int)
            record.update(share=hits["back"]/resolved,
                          month=intervals([r["date"] for r in subset], flags, lambda x: x[0]/x[1]))
    return result


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for period in ("early", "main"):
        rows = []
        for d, data in read(f"revisit_{period}_events").items():
            if not data["events"]:
                continue
            day = get_day(d, index["days"])
            moves = signals(day)
            for i, event in enumerate(data["events"]):
                pair = rebounds(day, event, moves)
                for n, turn in enumerate(pair):
                    j = turn["bar"]
                    view = prefix(day, j+1)
                    if rebounds(view, event, signals(view)) != pair[:n+1]:
                        return None
                    if not n:
                        if turn["rebound"] >= 0:
                            continue
                        groups = ["first_outside"]
                    else:
                        first = pair[0]["trough"]
                        groups = ["second"]
                        if turn["trough"] < first:
                            groups.extend(["lower", "regained" if turn["rebound"] >= first else "below"])
                        else:
                            groups.append("held")
                    rows.append(dict(date=d, event=i, groups=groups, **turn,
                                     outcome=outcome(day, event, j)))
        stats = analyze(rows)
        print(period, stats, flush=True)
        write(f"revisit_{period}_probes", dict(rows=rows, stats=stats))
    return True


if __name__ == "__main__":
    print(run())
