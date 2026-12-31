"""Attribution only. Historical date ablations are never inputs to a trading signal."""
from collections import Counter

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_fixed_clock import read, write
from .m1_live_structure import second_path
from .m1_recent import PERIOD


SOURCE = "two_directions_recent_0_"
MODES = ("base", "retry", "except", "only")


def run():
    events = read(SOURCE+"events")["days"]
    original = read(SOURCE+"books")
    logs = read(SOURCE+"trades")
    # Find the first changed order inside the first winning account with a shifted end.
    left, right = (original[m+"-0-0"][0] for m in ("base", "retry"))
    pair = next(((a, b) for a, b in zip(left, right) if a[0] == b[0] and a[1] != b[1]
                 and a[2] == b[2] == "target_reached"), None)
    if pair is None:
        return None
    first, last = pair[0][0][:10], min(a[1][:10] for a in pair)
    changed = [d for d, r in events.items() if first <= d <= last and r["change"]]
    if len(changed) != 1:
        return None
    focus = changed[0]

    def rebuild(day, base, distance):
        paths = dict.fromkeys(MODES, base)
        event = events[day.date]["change"]
        if event:
            pos = int(day.times[base[0][0]] < 360)
            candidate, action = second_path(day, base, pos, event["minor"])
            if not candidate or action != event["action"]:
                return None
            paths["retry"] = candidate
            paths["only" if day.date == focus else "except"] = candidate
        return paths, dict.fromkeys(MODES, {}), dict.fromkeys(MODES, limited(day, base)), {}, Counter()

    name = replay((*PERIOD, 0), study="two_attribution", modes=MODES, builder=rebuild)
    if not name:
        return None
    books = read(name+"_books")
    if (any(books[k] != value for k, value in original.items() if k.startswith("retry-"))
            or read(name+"_trades")["retry"] != logs["retry"]):
        return None
    for mode in MODES:
        print(focus, mode, [a[1][:10] for a in books[mode+"-0-0"][0] if a[2] == "target_reached"])
    lookup = {m: {t["entry"]: t for t in logs[m] if t["ounces"] == 20} for m in ("base", "retry")}
    watch = {t["entry"]: t for t in read("structure_recent_0_trades")["watch"] if t["ounces"] == 20}
    pairs = []
    cuts = []
    for d, row in events.items():
        if row["change"]:
            key = row["change"]["entry"]
            a, b = lookup["base"].get(key), lookup["retry"].get(key)
            if a and b and a["side"] == -b["side"]:
                pairs.append(dict(entry=key, old=a["pnl"], new=b["pnl"]))
        hit = row["prior"]
        if not hit:
            continue
        a, b = lookup["base"].get(hit["entry"]), watch.get(hit["entry"])
        if a and b and a["exit"] > b["exit"] == hit["exit"] and a["side"] == b["side"]:
            direction = hit["major"][0] if hit["major"] else 0
            cuts.append(dict(date=d, side=a["side"], relation=direction*a["side"],
                             original=a["pnl"], closed=b["pnl"]))
    print("Matched", len(pairs), sum(p["old"] for p in pairs), sum(p["new"] for p in pairs))
    print("Earlier exits", Counter(r["relation"] for r in cuts))
    return write(name+"_comparison", dict(focus=focus, pairs=pairs, cuts=cuts))


if __name__ == "__main__":
    print(run())
