"""Compare only information visible at a given close, then expose equal-distance outcomes."""
from collections import Counter, defaultdict

from .m1_bollinger import N, bands
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day


ANCHORS = ("2022-11-14T06:06", "2022-04-11T06:54", "2023-03-21T14:45", "2022-03-07T17:30")
STAGES = ("break", "back", "exit", "pull", "decision")


def identity(r, stage):
    """Include only the stage reached. At the return, the first exit is still unknown."""
    v = r["phases"].get(stage)
    if v is None:
        return None
    tag = [r["side"], v["position"]]
    if stage != "break" and r["path"]["recovery"] != "inside":
        return None
    if stage in ("exit", "pull", "decision"):
        tag.append(r["path"]["race"])
    if stage == "decision":
        tag.append(r["path"]["test"]["result"])
    return tuple(tag)


def distance(a, b, stage):
    x, y = a["phases"][stage], b["phases"][stage]
    cents = abs(x["offset"]-y["offset"])+abs(x["remaining"]-y["remaining"])+abs(a["unit"]-b["unit"])
    return cents, abs(x["price"]-y["price"])


def freeze(rows):
    pairs = []
    for stage in STAGES:
        grouped = defaultdict(list)
        for r in rows:
            key = identity(r, stage)
            if key is not None:
                grouped[key].append(r)
        for a in rows:
            if a["source"][:16] not in ANCHORS:
                continue
            others = grouped.get(identity(a, stage), [])
            match = min(((distance(a, b, stage), b["source"]) for b in others
                         if b["day"] != a["day"]), default=None)
            if match:
                pairs.append(dict(stage=stage, anchor=a["source"], other=match[1], distance=match[0]))
        # Select an additional pair from available flat setups in each direction.
        if stage in ("back", "decision"):
            for key, group in grouped.items():
                if key[1] != "flat" or (stage == "decision" and key[-1] != "extended"):
                    continue
                pair = min(((distance(a, b, stage), a["source"], b["source"])
                            for i, a in enumerate(group) for b in group[i+1:] if a["day"] != b["day"]),
                           default=None)
                if pair:
                    pairs.append(dict(stage=stage, anchor=pair[1], other=pair[2], distance=pair[0]))
    return pairs


def middle_order(r):
    middle = r.get("middle")
    back = r["path"].get("back")
    if middle is None:
        return "neither" if back is None else "low_only"
    if back is None:
        return "mid_only"
    if middle["offset"] == back:
        return "same"
    return "mid_first" if middle["offset"] < back else "low_first"


def decompose(r):
    """Separate the change in the quote from the change in the 20-close mean."""
    a, b = r["phases"]["break"], r.get("middle")
    if a["mean20"] is None or not b:
        return None
    s = r["side"]
    price = s*20*(b["price"]-a["price"])
    line = s*(a["mean20"]-b["mean20"])
    return dict(price20=price, line20=line, gap20=s*(a["mean20"]-20*a["price"]),
                recovered=s*(b["price"]-r["bottom"]) > 0,
                frozen=s*(20*b["price"]-a["mean20"]) >= 0)


def band_context(day, records):
    """Count fresh same-side breaks since C, resetting on a return to the moving mean."""
    q = day.q
    sums, outside = bands(q.close[:day.cutoff])
    loc = {v: i for i, v in enumerate(q.stamps)}
    result = {}
    for r in records:
        s = r["side"]
        a, b = loc[r["source"]], loc[r["phases"]["break"]["stamp"]]
        hits = []
        for j in range(a, b+1):
            if j < N or day.times[j]-day.times[j-N] != N:
                hits.clear()
                continue
            if s*(N*int(q.close[j])-int(sums[j])) >= 0:
                hits.clear()
            if outside[j] == -s and outside[j-1] != -s:
                hits.append(q.stamps[j])
        label = ("missing" if b < N or day.times[b]-day.times[b-N] != N else
                 "inside" if outside[b] != -s else "along" if outside[b-1] == -s else
                 "repeat" if len(hits) > 1 else "first")
        result[r["source"]] = dict(label=label, hits=hits)
    return result


def summarize(rows, future):
    data = defaultdict(Counter)
    for r in rows:
        p = r["path"]
        data["recovery"][p["recovery"]] += 1
        data["middle"][middle_order(r)] += 1
        change = decompose(r)
        if change:
            data["at_middle"]["known"] += 1
            data["at_middle"]["no_progress"] += int(change["price20"] <= 0)
            data["at_middle"]["mean_moved_more"] += int(change["line20"] > change["price20"])
            data["at_middle"]["original_mean"] += int(change["frozen"])
            data["at_middle"]["back_above_low"] += int(change["recovered"])
        if r.get("middle", {}).get("offset") == 0:
            data["middle_at_break"][middle_order(r)] += 1
        if p["recovery"] != "inside":
            if "back" not in p:
                data["missing_back"][r["limit"]] += 1
            continue
        data["inside"][p["race"]] += 1
        data["inside_middle"][middle_order(r)] += 1
        v = r["phases"]["back"]
        near = "upper" if v["remaining"] < v["offset"] else "lower" if v["remaining"] > v["offset"] else "tie"
        data["near_"+near][p["race"]] += 1
        data["from_back"][future[r["source"]]["back"]["result"]] += 1
        if p["race"] == "unfinished":
            data["no_exit"][r["limit"]] += 1
            continue
        test = p["test"]
        label = p["race"]+"_"+test["result"]
        data["retest"][label] += 1
        if "touch" in test:
            data["touch"][label] += 1
        if "later" in p:
            data["later"][p["later_test"]["result"]] += 1
        if "decision" not in test:
            data["no_decision"][r["limit"]] += 1
            continue
        hit = future[r["source"]]["decision"]["result"]
        data[label][hit] += 1
        if test["result"] == "extended":
            data[label+"_position"][r["phases"]["decision"]["position"]] += 1
    return dict(data)


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for period in ("early", "main"):
        data = read(f"levels_{period}_paths")
        rows = [r for group in data.values() for r in group]
        pairs = freeze(rows)
        context = {}
        for d, group in data.items():
            if group:
                context.update(band_context(get_day(d, index["days"]), group))
        future = read(f"levels_{period}_outcomes")["future"]
        if len(rows) != len(future) or any(r["source"] not in future for r in rows):
            return None
        counts = summarize(rows, future)
        counts["band"] = Counter(x["label"] for x in context.values())
        repeats = [r for r in rows if context[r["source"]]["label"] == "repeat"]
        counts["repeat"] = summarize(repeats, future)
        write(f"levels_{period}_comparison", dict(pairs=pairs, counts=counts, bands=context,
              changes={r["source"]: decompose(r) for r in rows}))
        print(period, len(pairs), counts["inside"], counts["retest"], flush=True)
    return True


if __name__ == "__main__":
    print(run())
