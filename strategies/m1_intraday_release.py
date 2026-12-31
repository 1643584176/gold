"""Same first instruction and initial stop, with and without independent later signals."""
from collections import Counter
from statistics import median

import numpy as np

from .m1_accounts import limited
from .m1_execution import cut
from .m1_fixed_clock import read, write
from .m1_intraday_wave import SOURCE, Study, evaluate, trailing
from .m1_market import prefix
from .m1_recent import PERIOD
from .m1_revisit_replay import merge
from .m1_two_directions import step


LABEL = "intraday_release"
NAME = LABEL+"_recent_0"
MODES = ("base", "hold", "track", "hold_add", "track_add", "post")


def giveback(view, k, side):
    """First completed two-step reversal, with no reference to the pending price."""
    top = side*int(view.q.close[k-1])
    for j in range(k, len(view.q.close)):
        x = side*int(view.q.close[j])
        top = max(top, x)
        if top-x >= 2*step(view, j) and view.times[j+1]-view.times[j] == 1:
            return j+1
    return None


def tracked(day, first):
    """Cut the frozen trade. Its initial stop is sometimes anchored to an earlier bar."""
    k, side, _, _, end = first[:5]
    values = side*day.q.close[k-1:end]
    if len(values) <= 1:
        return first
    top = np.maximum.accumulate(values)
    for i in np.flatnonzero(top[1:] > values[1:]):
        j = k+int(i)
        if (top[i+1]-values[i+1] >= 2*step(day, j)
                and day.times[j+1]-day.times[j] == 1):
            if giveback(prefix(day, j+1), k, side) != j+1:
                return None
            return cut(first, j+1)
    return first


def later_orders(day, events, first):
    """All independent opportunities after the first regular entry, including conflicts."""
    additions = []
    for k, label, side in events:
        if k <= first[0] or label != "expand" or side != 1:
            continue
        if k >= day.cutoff or day.times[k]-day.times[k-1] != 1:
            return None
        trade = trailing(day, k, side)
        if trade is not None:
            additions.append(trade)
    return additions


def build(day, base, events):
    first = limited(day, base)[0]
    short = tracked(day, first)
    extra = later_orders(day, events, first)
    if short is None or extra is None or first[:4] != short[:4]:
        return None
    paths = dict(base=base, hold=(first,), track=(short,))
    guards = dict(base=(first,), hold=(first,), track=(short,))
    choices = {}
    for mode, seq in (("hold_add", (first,)), ("track_add", (short,)), ("post", base)):
        paths[mode], chosen = merge(day, seq, enumerate(extra))
        guards[mode] = (short,) if mode == "track_add" else (first,)
        choices[mode] = sorted(chosen)
    old = day.q.stamps[first[4]]
    info = dict(entry=day.q.stamps[first[0]], side=first[1], price=first[2],
                hold_end=old, track_end=day.q.stamps[short[4]],
                stop=first[3], choices=choices, signals=[day.q.stamps[t[0]] for t in extra],
                new_slots=[day.q.stamps[t[0]] for t in extra if short[4] < t[0] <= first[4]])
    return paths, guards, info


class Release(Study):
    def __init__(self, signals):
        super().__init__(signals, modes=MODES)
        self.days = {}

    def __call__(self, day, base, distance):
        plan = self.signals[day.date]
        if plan["previous"] >= day.date:
            return None
        result = build(day, base, plan["events"])
        if result is None:
            return None
        paths, guards, record = result
        self.days[day.date] = record
        for m in self.modes[1:]:
            for seq in (paths[m], guards[m]):
                if any(t[4] >= u[0] for t, u in zip(seq, seq[1:])):
                    return None
                for t in seq:
                    self.expected[m][day.q.stamps[t[0]]] = [t[1], t[2], t[3], day.q.stamps[t[4]]]
        return paths, dict.fromkeys(self.modes, {}), guards, {}, Counter()


def differences(daily, left, right):
    """Complete daily equity changes. Include dates without an additional trade."""
    v = [row[right]-row[left] for row in daily.values()]
    return dict(n=len(v), improved=sum(x > 0 for x in v), worse=sum(x < 0 for x in v),
                unchanged=v.count(0), total=sum(v), increases=sum(x for x in v if x > 0),
                decreases=sum(x for x in v if x < 0), without_five=sum(sorted(v)[:-5]))


def review(days):
    books, logs = read(NAME+"_books"), read(NAME+"_trades")
    accounts, daily = {}, {date: {} for date in days}
    for m in MODES:
        book = books[m+"-0-0"]
        done = [a[3] for a in book[0] if a[2] != "pending"]
        totals, first = Counter(), {}
        for t in logs[m]:
            totals[t["entry"][:10]] += t["pnl"]
            first.setdefault(t["entry"][:10], t)
        if any(t["exit"] >= u["entry"] for t, u in zip(logs[m], logs[m][1:])):
            return None
        for date, row in daily.items():
            if m in ("hold", "track", "hold_add", "track_add"):
                fill = first.get(date)
                if (not fill or fill["ounces"] != 20 or
                        any(fill[k] != days[date][k] for k in ("entry", "side", "price", "stop"))):
                    return None
            row[m] = book[-1].get(date, 0)
            if row[m] != totals[date]:
                return None
        accounts[m] = dict(median=median(done), worst=min(done), best=max(done),
                           net_closed=sum(done), no_top5=sum(sorted(book[-1].values())[:-5]))
    for d, v in daily.items():
        v["released"] = int(days[d]["track_end"] < days[d]["hold_end"])
        v["new_signal"] = int(bool(days[d]["new_slots"]))
    contrasts = {}
    for left, right in (("hold", "track"), ("hold", "hold_add"), ("track", "track_add"),
                        ("hold_add", "track_add"), ("hold", "track_add"), ("base", "post")):
        label = left+"_"+right
        contrasts[label] = {"all": differences(daily, left, right)}
        for flag in ("released", "new_signal"):
            subset = {d: v for d, v in daily.items() if v[flag]}
            contrasts[label][flag] = differences(subset, left, right)
    return write(NAME+"_audit", dict(days=days, daily=daily, contrasts=contrasts, accounts=accounts))


def run():
    data = read(SOURCE)
    if tuple(data["period"]) != PERIOD:
        return None
    study = Release(data["signals"])
    if not evaluate(LABEL, study):
        return None
    return review(study.days)


if __name__ == "__main__":
    print(run())
