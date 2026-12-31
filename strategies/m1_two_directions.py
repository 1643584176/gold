"""Price-driven cross-session direction and intraday direction, observed on closed M1 bars."""
from collections import Counter
from copy import copy

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, net, order, stop_distance, valid
from .m1_fixed_clock import read, write
from .m1_live_structure import second_path, stream
from .m1_market import get_day, prefix
from .m1_recent import PERIOD


MODES = ("base", "agree", "retry", "resume")


class Major:
    """Carry confirmed structure across sessions. Width is measured at the running extreme."""
    def __init__(self):
        self.high = self.low = None
        self.trend = 0
        self.pivots = ()
        self.armed = self.live = None

    def advance(self, price, stamp):
        if self.high is None:
            self.high = self.low = price
        self.high, self.low = max(price, self.high), min(price, self.low)
        if self.live and self.live[0]*(price-self.live[1]) <= 0:
            self.live = None
        point = None
        if self.trend != 1 and price-self.low >= stop_distance(self.low):
            point, self.trend, self.high = self.low, 1, price
        elif self.trend != -1 and self.high-price >= stop_distance(self.high):
            point, self.trend, self.low = self.high, -1, price
        if point is not None:
            self.pivots = (*self.pivots[-2:], point)
            self.armed = None
            if len(self.pivots) == 3:
                a, b, c = self.pivots
                if self.trend*(c-a) > 0:
                    self.armed = self.trend, c, b
        if self.armed and self.armed[0]*(price-self.armed[2]) > 0:
            self.live = (*self.armed, stamp)
            self.armed = None
        return self.live

    def scan(self, day):
        output = []
        n = min(day.cutoff, len(day.q.close))
        clock = day.times[:n].tolist()
        for j, p in enumerate(day.q.close[:n].tolist()):
            if j and clock[j]-clock[j-1] != 1:
                self.__init__()
            output.append(self.advance(p, day.q.stamps[j]))
        return output


def step(day, j):
    return max(3*int(day.q.spread[j]), (stop_distance(day.q.close[j])+3)//4)


def direction(state):
    return state[0] if state else 0


def exit_at(day, major, minor, trade):
    """The opposing small structure must have formed after the actual entry."""
    k, side, _, _, end = trade[:5]
    for j in range(k, min(day.cutoff-1, end)):
        if (direction(major[j]) == direction(minor[j]) == -side and minor[j][3] >= k
                and day.times[j+1]-day.times[j] == 1):
            return j+1
    return None


def resumption(day, major, minor, after):
    """Require a pullback inside a live major trend, then a fresh matching small break."""
    armed = 0
    for j in range(after, min(day.cutoff-1, len(major))):
        big, small = direction(major[j]), direction(minor[j])
        if big != armed or (j and day.times[j]-day.times[j-1] != 1):
            armed = 0
        if not big or not small or minor[j][3] != j:
            continue
        if small == -big:
            armed = big
        elif armed == big:
            if day.times[j+1] >= 360 and day.times[j+1]-day.times[j] == 1:
                return j+1, big
            armed = 0
    return None


class Study:
    def __init__(self):
        self.major = Major()
        idx = read("quote_index")["days"]
        for d in read("base_recent_scope")["warmup"]:
            self.major.scan(get_day(d, idx))
        self.events = {}
        self.previous = read("structure_recent_0_events")["planned"]

    def __call__(self, day, base, distance):
        pos = int(day.times[base[0][0]] < 360)
        k = base[pos][0]
        q, start = day.q, k-1
        initial = copy(self.major)
        big = self.major.scan(day)
        fast = stream(day, start, step(day, start))
        full = stream(day, 0, step(day, 0))
        checks = set()
        counts = Counter()
        note = dict(cut=None, change=None, entries=[], prior=None, retry_state=None)
        self.events[day.date] = note

        def check(i, whole=False):
            key = i, whole
            if key not in checks:
                view = prefix(day, i)
                a = 0 if whole else start
                if (copy(initial).scan(view) != big[:i]
                        or stream(view, a, step(view, a)) != (full if whole else fast)[:i]):
                    return False
                checks.add(key)
            return True

        old = self.previous[day.date]["cuts"].get("watch")
        if old:
            j = q.stamps.index(old["signal"])
            if not check(j+1) or direction(fast[j]) != old["side"]:
                return None
            note["prior"] = dict(old, major=big[j])
        paths = dict.fromkeys(MODES, base)
        primary = dict.fromkeys(MODES, limited(day, base))
        for n, trade in enumerate(base[pos:], pos):
            i = exit_at(day, big, fast, trade)
            if i is None:
                continue
            if not check(i):
                return None
            closed = cut(trade, i)
            paths["agree"] = base[:n]+(closed,)
            note["cut"] = dict(entry=q.stamps[trade[0]], exit=q.stamps[i], pnl=net(closed),
                               major=big[i-1], minor=fast[i-1])
            counts["agree"] += 1
            break
        if len(base) > pos+1:
            i, side = base[pos+1][:2]
            if not check(i):
                return None
            note["retry_state"] = dict(entry=q.stamps[i], original=side, major=big[i-1],
                                       minor=fast[i-1], price=int(q.close[i-1]))
            if (direction(big[i-1]) == direction(fast[i-1]) == -side
                    and day.times[i]-day.times[i-1] == 1):
                seq, action = second_path(day, base, pos, fast[i-1])
                if not seq:
                    return None
                paths["retry"] = seq
                note["change"] = dict(entry=q.stamps[i], side=-side, action=action,
                                      major=big[i-1], minor=fast[i-1])
                counts[action] += 1
        # This plan owns its regular entries. No substitution on a day without a signal.
        regular = ()
        after = 0
        for _ in range(3):
            found = resumption(day, big, full, after)
            if not found:
                break
            i, side = found
            if (not check(i, True)
                    or resumption(prefix(day, i), big[:i], full[:i], after) != found):
                return None
            trade = order(day, i, side)
            if not valid(trade):
                break
            j = exit_at(day, big, full, trade)
            if j is not None:
                if not check(j, True):
                    return None
                trade = cut(trade, j)
            regular += (trade,)
            note["entries"].append(dict(entry=q.stamps[i], side=side, major=big[i-1],
                                        minor=full[i-1], exit=q.stamps[trade[4]]))
            after = trade[4]+1
        counts["new_plan"] += len(regular)
        counts["no_regular"] += int(not regular)
        paths["resume"] = base[:pos]+regular
        primary["resume"] = regular[:1]
        if any(a[4] >= b[0] for seq in paths.values() for a, b in zip(seq, seq[1:])):
            return None
        return paths, dict.fromkeys(MODES, {}), primary, {}, counts


def run():
    study = Study()
    name = replay((*PERIOD, 0), study="two_directions", modes=MODES, builder=study)
    if not name:
        return None
    logs = read(name+"_trades")
    actual = Counter()
    for mode in MODES[1:]:
        for t in logs[mode]:
            if t["ounces"] != 20:
                continue
            row = study.events[t["entry"][:10]]
            check = row["cut"] if mode == "agree" else row["change"]
            if mode == "resume":
                if t["entry"][11:16] >= "06:00":
                    if not any(r["entry"] == t["entry"] and r["side"] == t["side"]
                               and t["exit"] <= r["exit"] for r in row["entries"]):
                        return None
                    actual[mode] += 1
            elif check and check["entry"] == t["entry"]:
                if mode == "agree":
                    actual[mode] += int(check["exit"] == t["exit"] and check["pnl"] == t["pnl"])
                else:
                    actual[mode] += int(check["side"] == t["side"])
        if not actual[mode]:
            return None
    print(actual)
    return write(name+"_events", dict(period=PERIOD, days=study.events, actual=actual))


if __name__ == "__main__":
    print(run())
