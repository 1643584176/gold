"""VectorBT feature pass. No orders, no external feeds and no same-day range leakage."""
import csv
import os
from bisect import bisect_right
from datetime import timedelta

import numpy as np

from .m1_fixed_clock import OUTPUT, read, write
from .m1_market import DATA, FILES, get_day, parse_start
from .m1_ten_year import PERIOD


WINDOWS = (1, 3, 5)
FRAMES = {"H1": 60, "H4": 240, "D1": 1440}
HIGHER = {key: DATA/"market"/f"XAUUSD_{key}_2016_2026.csv" for key in FRAMES}
FEATURES = "vbt_levels_ten_features"


def signatures(paths):
    return [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in paths]


def native(frame):
    """The time a bar can first be used is its opening label plus its full duration."""
    end, sides = [], []
    width = timedelta(minutes=FRAMES[frame])
    with HIGHER[frame].open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            stamp = parse_start(row["time_utc"])
            if stamp.date().isoformat() < PERIOD[1]:
                continue
            if stamp.date().isoformat() >= PERIOD[3]:
                break
            end.append(stamp+width)
            sides.append(int(np.sign(float(row["close"])-float(row["open"]))))
    return end, sides


def at_entry(frame, stamp):
    end, sides = frame
    n = bisect_right(end, stamp)-1
    return [end[n].isoformat(), sides[n]] if n >= 0 else [None, 0]


def levels(high, low, opening, highest, lowest, last, eligible, lookback):
    """Each column uses only earlier sessions and closes strictly before the first order."""
    stride = np.lib.stride_tricks.sliding_window_view
    top, bottom = np.zeros_like(high), np.zeros_like(low)
    top[lookback:] = stride(high[:-1], lookback, axis=0).max(axis=-1)
    bottom[lookback:] = stride(low[:-1], lookback, axis=0).min(axis=-1)
    ok = (eligible > 0) & (bottom < opening) & (opening < top)
    above, below = highest > top, lowest < bottom
    edge = np.where(ok & (above ^ below), np.where(above, 1, -1), 0)
    side = np.where(edge > 0, np.sign(last-top), np.where(edge < 0, np.sign(last-bottom), 0))
    return top, bottom, edge, side


def generate():
    # This optional research environment uses NumPy kernels without a JIT build.
    os.environ["NUMBA_DISABLE_JIT"] = "1"
    os.environ["MPLCONFIGDIR"] = str(OUTPUT/"mpl_cache")
    import vectorbt as vbt

    index, scope, plans = (read(k) for k in ("quote_index", "base_ten_scope", "base_ten_plans"))
    files = [*FILES, *HIGHER.values(), OUTPUT/"base_ten_plans.json"]
    signature = signatures(files)
    if (index["files"] != signatures(FILES) or tuple(scope["period"]) != PERIOD
            or len(plans) != scope["sessions"]):
        return None
    frames = {key: native(key) for key in FRAMES}
    records, observations = [], {}
    for d in sorted(index["days"]):
        if not PERIOD[1] <= d < PERIOD[3]:
            continue
        day = get_day(d, index["days"])
        if day.cutoff == 0:
            continue
        q = day.q
        if day.cutoff == len(day.times) or (d >= PERIOD[2] and d not in plans):
            return None
        maximum = minimum = last = eligible = 0
        if d in plans:
            row = plans[d]
            stamp = row.get("both", row["base"])[0][0]
            k = q.stamps.index(stamp)
            if day.times[k] >= 360:
                if k < 1 or k >= day.cutoff or len(records) < max(WINDOWS):
                    return None
                maximum, minimum, last = max(q.close[:k]), min(q.close[:k]), q.close[k-1]
                eligible = int(day.times[k]-day.times[0] == k)
                context = {key: at_entry(series, parse_start(stamp)) for key, series in frames.items()}
                observations[d] = dict(row=len(records), entry=stamp, signal=q.stamps[k-1],
                                       close=last, contiguous=eligible, context=context)
        records.append((q.high[:day.cutoff].max(), q.low[:day.cutoff].min(), q.op[0],
                        maximum, minimum, last, eligible))
    factory = vbt.IndicatorFactory(
        input_names=["h", "l", "opening", "highest", "lowest", "last", "eligible"],
        param_names=["lookback"], output_names=["top", "bottom", "edge", "side"]
    ).from_apply_func(levels)
    result = factory.run(*np.asarray(records, dtype=np.int64).T, list(WINDOWS))
    outputs = np.stack([field.to_numpy() for field in
                        (result.top, result.bottom, result.edge, result.side)], axis=-1)
    for event in observations.values():
        values = outputs[event.pop("row")]
        event["levels"] = {str(n): v.tolist() for n, v in zip(WINDOWS, values, strict=True)}
    if signatures(files) != signature:
        return None
    print("VectorBT", vbt.__version__, "days", len(observations), "windows", WINDOWS, flush=True)
    return write(FEATURES, dict(files=signature, version=vbt.__version__, events=observations))


if __name__ == "__main__":
    print(generate())
