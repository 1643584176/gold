"""Compare opposite GBPUSD positions at identical entries. XAUUSD is a feature only."""
from itertools import groupby
from datetime import date

from .gbpusd_ftmo import PERIODS, evaluate, metrics, replay, save
from .gbpusd_m1 import CUTOFF, DATA, STEP, plans, prepare


GOLD = DATA / "market/XAUUSD_M1_2016_2026.csv"
CHOICES = ("resume", "reverse", "with_gold", "gold_support")


def sparse_checks(data):
    """Separate sensitivity to long idle stretches and to the 2020 starting year."""
    plans_by_day = {d: day["gold_support"] for d, day in data.items()}
    checks = {}
    for first in ("2020-01-01", "2021-01-01", "2024-01-01"):
        for idle in (None, 30):
            start, end = date.fromisoformat(first), date.fromisoformat(PERIODS["main"][1])
            rows, _, daily = replay(plans_by_day, start, end, idle_limit=idle)
            checks[f"{first}_{idle}"] = dict(summary=metrics(rows, False), accounts=rows,
                                             net_ex5=sum(sorted(daily.values())[:-5])/100)
    save("pullback_sparse_checks", checks)


def pullbacks(times, close):
    """Track 25-pip reversals. Record only completed legs of at least 50 pips."""
    direction = 0
    for i, price in enumerate(close):
        if times[i] >= CUTOFF-1:
            break
        if i == 0 or times[i] != times[i-1]+1:
            direction, lo, hi = 0, i, i
            continue
        if not direction:
            if price <= close[lo]:
                lo = i
            if price >= close[hi]:
                hi = i
            if close[hi]-close[lo] >= STEP:
                direction = 1 if hi == i else -1
                start, peak = (lo, hi) if direction == 1 else (hi, lo)
            continue
        retrace = direction*(close[peak]-price)
        if retrace <= 0:
            peak = i
        elif retrace >= STEP:
            if direction*(close[peak]-close[start]) >= 2*STEP and times[i] >= 59:
                yield i, start, peak, direction
            direction, start, peak = -direction, peak, i


def compare(start, end):
    events = {}
    with GOLD.open(encoding="utf-8") as stream:
        next(stream)
        grouped = groupby(stream, key=lambda line: line[:10])
        current = next(grouped, None)

        def orders(day, minutes, q):
            nonlocal current
            while current and current[0] < day:
                current = next(grouped, None)
            quotes = current[1] if current and current[0] == day else ()
            times, close = minutes.tolist(), q.close.tolist()
            signals = []
            candidates = list(pullbacks(times, close))
            wanted = {q.stamps[k] for i, _, peak, _ in candidates for k in (peak, i)}
            gold = {row[:25]: float(row.split(",")[4]) for row in quotes if row[:25] in wanted}
            for i, origin, peak, side in candidates:
                if i+1 == len(times) or times[i+1] != times[i]+1:
                    continue
                a, b = q.stamps[peak], q.stamps[i]
                if a not in gold or b not in gold or gold[a] == gold[b]:
                    continue
                if list(pullbacks(times[:i+1], close[:i+1]))[-1:] != [(i, origin, peak, side)]:
                    return None
                choices = dict(resume=side, reverse=-side, with_gold=1 if gold[b] > gold[a] else -1)
                if choices["with_gold"] == side:
                    choices["gold_support"] = side
                signals.append((i, choices))
                events[day] = dict(start=q.stamps[origin], peak=a, signal=b,
                                   gold=[gold[a], gold[b]], choices=choices)
                break
            return plans(q, minutes, signals, CHOICES, limit=1)

        data = prepare(start, end, orders)
    if data:
        save("pullback_signals", events)
        sparse_checks(data)
        return evaluate(data, CHOICES, "pullback")


if __name__ == "__main__":
    compare("2017-01-01", "2026-12-30")
