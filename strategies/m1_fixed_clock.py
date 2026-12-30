"""Original CSV labels throughout the UTC+0 experiment, with separate replay artifacts."""
import json
from collections import deque

from .m1_baseline import generate
from .m1_clock_replay import PERIODS, replay
from .m1_direction_profit import classify
from .m1_directional import threshold
from .m1_market import DATA, FILES, get_day, quote_index
from .m1_setup import span


# Account results using the first regular signal for micro days must stay separate
# from historical ledgers that used the first available order, including early orders.
OUTPUT = DATA/"learning"/"m1_fixed_utc0"/"regular_micro"


def write(name, value):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT/(name+".json")
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, default=int, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)
    return path


def read(name):
    return json.loads((OUTPUT/(name+".json")).read_text(encoding="utf-8"))


def load(index, begin, end):
    return {d: get_day(d, index) for d in sorted(index) if begin <= d < end}


def rebuild():
    index = quote_index(FILES, OUTPUT/"quote_index.json")
    for period, warmup, start, end in PERIODS:
        days = load(index, warmup, end)
        plans = generate(days.values(), start=start)
        if not plans:
            return
        history, labels = deque(maxlen=20), {}
        for d, day in days.items():
            if d >= start:
                if len(history) != 20:
                    return
                unit = threshold(history)
                bars = list(zip(day.times[:day.cutoff].tolist(), day.q.close[:day.cutoff].tolist()))
                labels[d] = dict(unit=unit, group=classify(bars, 4*unit), finer=classify(bars, 2*unit))
            history.append(span(day))
        name = "base_"+period
        write(name+"_scale", labels)
        print(write(name+"_plans", plans), flush=True)
        if not replay(days, plans, start, name, writer=write):
            return
        del days
    return True


if __name__ == "__main__":
    print(rebuild())
