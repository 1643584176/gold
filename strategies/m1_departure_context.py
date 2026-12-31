"""Descriptive M1 study of frozen zone departures. No order or account logic."""
from collections import Counter, defaultdict

from .m1_fixed_clock import read, write
from .m1_prior_excursion import NAME
from .m1_recent_quotes import sessions


def indicators(day):
    """Wilder smoothing from 14 changes. Ignore overnight and missing minutes."""
    q = day.q
    count = 0
    gain = loss = atr = 0.0
    for j in range(1, min(day.cutoff, len(q.close))):
        if day.times[j] - day.times[j-1] != 1:
            gain = loss = atr = 0.0
            count = 0
            continue
        prev = int(q.close[j-1])
        delta = int(q.close[j]) - prev
        tr = max(int(q.high[j]), prev) - min(int(q.low[j]), prev)
        ratio = tr / atr if count >= 14 and atr else None
        count += 1
        n = min(14, count)
        gain += (max(delta, 0) - gain) / n
        loss += (max(-delta, 0) - loss) / n
        atr += (tr - atr) / n
        if ratio is not None and gain + loss:
            yield j, (100 * gain / (gain + loss), ratio)


def follow(day, j, side, width):
    """Compare symmetric displacements from the departure close, even after reentry."""
    p = day.q.close
    for k in range(j+1, min(day.cutoff, len(p))):
        if day.times[k] - day.times[k-1] != 1:
            return "gap"
        distance = side * (int(p[k]) - int(p[j]))
        if abs(distance) >= width:
            return "extend" if distance > 0 else "reverse"
    return "cutoff"


def run():
    days = sessions()
    source = read(NAME + "events")
    if not days or days.keys() != source.keys():
        return None
    events = {}
    counts = defaultdict(Counter)
    for date, day in days.items():
        known = dict(indicators(day))
        for stamp, row in source[date]["events"].items():
            j, side, b = row["first"]-1, row["side"], row["band"]
            if (day.q.stamps[j+1] != stamp or day.q.close[j] != row["initial"]
                    or not b["lower"] <= day.q.close[j-1] < b["upper"]
                    or not (day.q.close[j] >= b["upper"] if side > 0
                            else day.q.close[j] < b["lower"])):
                return None
            rsi, multiple = known.get(j, (None, None))
            groups = ["all"]
            if rsi is None:
                groups.append("warmup")
            else:
                extreme = rsi >= 70 if side > 0 else rsi <= 30
                strength = "extreme" if extreme else "ordinary"
                scale = "large" if multiple >= 2 else "normal"
                groups.extend(("ready", strength, scale, strength + "_" + scale))
            width = b["upper"] - b["lower"]
            result = follow(day, j, side, width)
            events[stamp] = dict(bar_open=day.q.stamps[j], side=side, width=width,
                                 rsi=rsi, tr_over_prior_atr=multiple, result=result)
            for group in groups:
                counts[group][result] += 1
                counts[date[:4] + "_" + group][result] += 1
    write("departure_context_recent", dict(events=events, counts=counts))
    return dict(counts)


if __name__ == "__main__":
    summary = run()
    if not summary:
        print("Missing or inconsistent recent sessions or departure events.")
    for label, outcomes in sorted((summary or {}).items()):
        decided = outcomes["extend"] + outcomes["reverse"]
        print(label, dict(outcomes), round(100 * outcomes["extend"] / decided, 2) if decided else "-")
