"""Track the best confirmed close of a price-defined trend across trading sessions."""
from collections import Counter
from copy import copy

from .m1_accounts import INITIAL, TARGET, limited
from .m1_bollinger_replay import replay
from .m1_fixed_clock import read, write
from .m1_live_structure import second_path, stream
from .m1_market import get_day, prefix
from .m1_recent import PERIOD
from .m1_two_directions import Major, direction, step


GROUPS = ("stalled", "advanced")
MODES = ("base", *(g+"_"+action for g in GROUPS for action in ("skip", "flip")))


class Trend(Major):
    """Consecutive confirmations in the same live direction share one record."""
    def __init__(self):
        super().__init__()
        self.at_high = self.at_low = None
        self.turns = ()
        self.origin = self.confirmed = self.record = None

    def advance(self, price, stamp):
        if self.high is None or price > self.high:
            self.at_high = stamp
        if self.low is None or price < self.low:
            self.at_low = stamp
        previous, side = self.trend, direction(self.live)
        state = super().advance(price, stamp)
        if self.trend != previous:
            if self.trend > 0:
                pivot, self.at_high = self.at_low, stamp
            else:
                pivot, self.at_low = self.at_high, stamp
            self.turns = (*self.turns[-2:], pivot)
        if not state:
            self.origin = self.confirmed = self.record = None
            return None
        if side != state[0]:
            self.origin = self.pivots[0], self.turns[0]
            self.confirmed = stamp
            self.record = price, stamp
        elif side*(price-self.record[0]) > 0:
            self.record = price, stamp
        return state, self.origin, self.confirmed, self.record


def status(item):
    return direction(item[0]) if item else 0


def classify(day, slow, fast, first, retry):
    """Freeze the record before entry. Exclude the stop bar and the entire flat interval."""
    k, side, _, _, stop = first[:5]
    state = slow[k-1]
    q = day.q
    row = dict(entry=q.stamps[k], side=side, stop=q.stamps[stop], at_entry=state,
               at_retry=slow[retry-1], small=fast[retry-1], price=int(q.close[retry-1]),
               signal=q.stamps[retry-1], group=None, eligible=False)
    if status(state) != side:
        return row
    if day.times[retry]-day.times[k-1] != retry-k+1:
        row["group"] = "gap"
        return row
    if k >= stop:
        row["group"] = "no_close"
        return row
    prices = q.close[k:stop]
    best = k+int(prices.argmax() if side > 0 else prices.argmin())
    extreme = int(q.close[best])
    updated = side*(extreme-state[3][0]) > 0
    row.update(best=extreme, best_at=q.stamps[best], group="advanced" if updated else "stalled",
               eligible=direction(fast[retry-1]) == -side)
    return row


def plan(day, base, pos, group, small):
    paths = dict.fromkeys(MODES, base)
    paths[group+"_skip"] = base[:pos+1]
    replacement, action = second_path(day, base, pos, small)
    if not replacement or action != "flip":
        return None
    paths[group+"_flip"] = replacement
    return paths


class Study:
    def __init__(self):
        self.trend = Trend()
        idx = read("quote_index")["days"]
        for d in read("base_recent_scope")["warmup"]:
            self.trend.scan(get_day(d, idx))
        self.events = {}
        self.first = {}

    def __call__(self, day, base, distance):
        initial = copy(self.trend)
        slow = self.trend.scan(day)
        pos = int(day.times[base[0][0]] < 360)
        first = base[pos]
        k = first[0]
        self.first[day.date] = slow[k-1]
        paths = dict.fromkeys(MODES, base)
        counts = Counter()
        if len(base) > pos+1:
            i, side = base[pos+1][:2]
            if side != first[1] or i <= first[4]:
                return None
            start = k-1
            fast = stream(day, start, step(day, start))
            row = classify(day, slow, fast, first, i)
            # The retry decision sees only its pending clock tick and earlier bars.
            view = prefix(day, i)
            past = copy(initial).scan(view)
            short = stream(view, start, step(view, start))
            if (row != classify(view, past, short, first[:5], i)
                    or copy(initial).scan(prefix(day, k))[-1] != slow[start]):
                return None
            row["retry"] = day.q.stamps[i]
            self.events[day.date] = row
            if row["eligible"]:
                group = row["group"]
                paths = plan(day, base, pos, group, row["small"])
                if not paths or any(a[4] >= b[0] for seq in paths.values()
                                    for a, b in zip(seq, seq[1:])):
                    return None
                counts[group] += 1
        primary = dict.fromkeys(MODES, limited(day, base))
        return paths, dict.fromkeys(MODES, {}), primary, {}, counts


def run():
    study = Study()
    name = replay((*PERIOD, 0), study="trend_record", modes=MODES, builder=study)
    if not name:
        return None
    logs = read(name+"_trades")
    daily = {m: {t["entry"]: t for t in seq if t["ounces"] == 20} for m, seq in logs.items()}
    observed, matched = [], {}
    for r in study.events.values():
        tr = daily["base"].get(r["retry"])
        if tr:
            observed.append(dict(r, pnl=tr["pnl"]))
    for group in GROUPS:
        keys = {r["retry"]: r for r in study.events.values() if r["eligible"] and r["group"] == group}
        flip, skip = group+"_flip", group+"_skip"
        flipped = [k for k, r in keys.items() if k in daily[flip] and daily[flip][k]["side"] == -r["side"]]
        if (not flipped or any(k in daily[skip] for k in keys)
                or any(k in daily[flip] and k not in flipped for k in keys)):
            return None
        paired = [k for k in flipped if k in daily["base"]]
        opening = {}
        for t in logs[skip]:
            opening.setdefault(t["entry"][:10], t["balance"]-t["pnl"])
        # A defensive account never offers a retry, even if the original first stop matches.
        skipped = [k for k, r in keys.items() if k in daily["base"] and r["entry"] in daily[skip]
                   and opening[k[:10]] > INITIAL-200000 and daily[skip][r["entry"]]["balance"] < TARGET
                   and daily[skip][r["entry"]]["exit"] == r["stop"]]
        if not skipped:
            return None
        matched[group] = dict(flipped=flipped, skipped=skipped, paired=paired,
                              old=sum(daily["base"][k]["pnl"] for k in paired),
                              new=sum(daily[flip][k]["pnl"] for k in paired))
        print(group, len(keys), len(flipped), len(skipped), len(paired))
    print("Actual", len(observed), Counter(r["group"] for r in observed))
    return write(name+"_events", dict(period=PERIOD, first=study.first, plans=study.events,
                                      observed=observed, matched=matched))


if __name__ == "__main__":
    print(run())
