"""Compare pre-peak M1 close counts on either side of a confirmed pullback."""
import json
from collections import Counter, defaultdict
from statistics import median

import numpy as np

from .m1_market import ROOT, get_day, quote_index, save
from .m1_retrace_scale import LABEL, MODELS, forecast, interval
from .m1_swing_retrace import resolve, setups


PANELS = {**MODELS, **{k+"_profile": v+("density",) for k, v in MODELS.items()}}


def profile(close, launch, side):
    """The prefix ends on the reversal. The first peak belongs to the drive."""
    path = side*(close[launch:]-close[-1])
    peak = int(path.argmax())
    width = int(path[peak])
    drive = path[1:peak+1]
    toward = int(np.count_nonzero((drive > 0) & (drive <= width)))
    away = int(np.count_nonzero((drive < 0) & (drive >= -width)))
    n = toward+away
    group = ("empty" if not n else "peak" if toward > away else
             "pullback" if toward < away else "equal")
    return dict(toward=toward, away=away, group=group, width=width,
                density=(toward-away)/n if n else 0., peak_index=launch+peak)


def attach(day, events):
    q, t = day.q, day.times[:day.cutoff]
    stamps = {s: i for i, s in enumerate(q.stamps[:day.cutoff])}
    edges = [0, *(np.flatnonzero(np.diff(t) != 1)+1).tolist(), day.cutoff]
    for r in events:
        b = stamps.get(r["bar"])
        if b is None:
            return False
        j = np.searchsorted(edges, b, side="right")
        a, z = edges[j-1], edges[j]
        prefix = q.close[a:b+1]
        current = list(setups(q.op[a:b+1], prefix, t[a:b+1], r["unit"]))
        if not current or any(r[key] != v for key, v in current[-1].items()):
            return False
        if q.stamps[a+r["i"]] != r["launch"]:
            return False
        values = profile(prefix, r["i"], r["side"])
        if values["width"] < r["unit"] or prefix[values["peak_index"]] != r["peak"]:
            return False
        r.update(values, first_peak=q.stamps[a+values["peak_index"]])
        result = resolve(q.op[a:z], q.close[a:z], r, "gap" if z < day.cutoff else "cutoff")
        if any(r[k] != v for k, v in result.items()):
            return False
    return True


def groups(rows):
    return {key: Counter(r["end"] for r in rows if r["group"] == key)
            for key in ("peak", "pullback", "equal", "empty")}


def durations(rows):
    """Post-outcome diagnostic only, split by which boundary was reached."""
    times = defaultdict(list)
    for r in rows:
        if r["group"] not in ("peak", "pullback") or r["end"] not in LABEL:
            continue
        dense = (r["end"] == "recover") == (r["group"] == "peak")
        key = "dense" if dense else "sparse"
        times[key].append(r["elapsed"])
        times[key+"_"+r["end"]].append(r["elapsed"])
    return {k: dict(n=len(v), median=median(v)) for k, v in times.items()}


def summarize(rows):
    # Both model families use identical observations, including ties.
    months = defaultdict(lambda: np.zeros(5+len(PANELS)))
    for r in rows:
        m = months[r["bar"][:7]]
        if r["end"] not in LABEL:
            continue
        y = LABEL[r["end"]]
        m[0] += 1
        if r["group"] in ("peak", "pullback"):
            j = 1 if r["group"] == "peak" else 3
            m[j:j+2] += [y, 1]
        m[5:] += [(r["scores"][k]-y)**2 for k in PANELS]
    result = dict(total=len(rows), groups=groups(rows), durations=durations(rows))
    values = np.array(list(months.values()))
    if not len(values) or not values[:, 0].sum():
        return result
    years = defaultdict(lambda: np.zeros(values.shape[1]))
    for month, row in months.items():
        years[month[:4]] += row
    total = values.sum(axis=0)
    n = len(values)
    draws = np.random.default_rng(20261229).multinomial(n, np.full(n, 1/n), 10000)@values
    good = draws[(draws[:, 2] > 0) & (draws[:, 4] > 0)]
    if len(good):
        result["difference_pp"] = interval(100*(good[:, 1]/good[:, 2]-good[:, 3]/good[:, 4]))
    draws = draws[draws[:, 0] > 0]
    result["brier"] = dict(zip(PANELS, (total[5:]/total[0]).tolist()))
    result["comparisons"] = {}
    for k in MODELS:
        i, j = (5+list(PANELS).index(name) for name in (k, k+"_profile"))
        diff = total[j]-total[i]
        by_year = {yr: float((v[j]-v[i])/v[0]) for yr, v in years.items() if v[0]}
        without = {yr: float((diff-(v[j]-v[i]))/(total[0]-v[0]))
                   for yr, v in years.items() if v[0] < total[0]}
        result["comparisons"][k] = dict(change=float(diff/total[0]), years=by_year,
                                        omit_year=without, interval=interval((draws[:, j]-draws[:, i])/draws[:, 0]))
    return result


def main():
    rows = json.loads((ROOT/"retrace_scale.json").read_text(encoding="utf-8"))["rows"]
    index = quote_index()
    days = defaultdict(list)
    for group in rows.values():
        for r in group:
            days[r["bar"][:10]].append(r)
    for date, events in days.items():
        if not attach(get_day(date, index), events):
            print("Could not reproduce reversal", date)
            return
    report = {}
    for name, group in rows.items():
        if not forecast(group, PANELS):
            print("Forecast failed", name)
            return
        main_rows = [r for r in group if r["bar"] >= "2020"]
        if any(abs(r["scores"][k]-r["all"][k]) > 1e-12 for r in main_rows for k in MODELS):
            print("Previous forecast mismatch", name)
            return
        report[name] = dict(early=groups([r for r in group if r["bar"] < "2020"]),
                            all=summarize(main_rows), first=summarize([r for r in main_rows if r["first"]]))
    print(save("retrace_profile", dict(rows=rows, report=report)))


if __name__ == "__main__":
    main()
