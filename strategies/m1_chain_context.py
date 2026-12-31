"""Match incoming swings for diagnostics. Replay the two groups on all eligible turns."""
from collections import Counter, defaultdict

from .m1_chain_replay import run as replay
from .m1_chain_timing import Approach
from .m1_execution import stop_distance
from .m1_fixed_clock import read, write
from .m1_level_chain import collect
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_two_directions import direction


class Context(Approach):
    def __init__(self):
        super().__init__()
        self.furthest = None
        self.count = 0

    def advance(self, bid, spread, stamp):
        previous, count = self.leg, self.count
        # Read the unconsumed levels just before the close. The new pivot
        # being confirmed cannot be pierced in the direction of confirmation.
        crossed = {}
        for side, quote in ((1, bid), (-1, -bid-spread)):
            for line, _, _ in reversed(self.unseen[side]):
                if quote <= -line:
                    break
                crossed[side] = -line
        record = super().advance(bid, spread, stamp)
        if self.leg != previous:
            self.count, self.furthest = 0, None
        value = crossed.get(self.leg)
        if value is not None and (self.furthest is None or value > self.furthest):
            self.count += 1
            self.furthest = value
        if record and record["kind"] == "early":
            width = max(3*spread, (stop_distance(bid)+3)//4)
            room = self.leg*(record["level"]-bid)-(spread if self.leg > 0 else 0)
            record["context"] = dict(incoming=count if previous else None,
                                     major=direction(self.major.live), room=room, width=width)
        return record


def match(records, *, subdivisions=1, by_hour=False):
    """Chronological matching without replacement. Never use a path outcome to form a pair."""
    slots = defaultdict(lambda: ([], []))
    pairs = []
    for r in records:
        x = r["context"]
        if x["incoming"] in (None, 1):
            continue
        key = (r["signal"][:7], r["side"], x["major"],
               subdivisions*x["room"]//x["width"], r["signal"][11:13] if by_hour else "")
        group = int(x["incoming"] >= 2)
        slot = slots[key]
        if slot[1-group]:
            prev = slot[1-group].pop()
            pairs.append([prev, r["signal"]] if group else [r["signal"], prev])
        else:
            slot[group].append(r["signal"])
    return pairs


def run():
    frozen = read("chain_timing_recent_signals")
    paths = read("chain_timing_recent_paths")
    if any(tuple(r["period"]) != PERIOD for r in (frozen, paths)):
        return None
    daily = collect(sessions(), Context)
    if not daily:
        return None
    for d, rows in daily.items():
        original = [{k: v for k, v in r.items() if k != "context"} for r in rows]
        if original != frozen["days"][d]:
            return None
    # Freeze every turn, even if no comparison case or resolved observation exists.
    write("chain_incoming_recent_signals", dict(period=PERIOD, days=daily))
    signals = [r for rows in daily.values() for r in rows if r["kind"] == "early"]
    pairs = match(signals)
    outcomes = {r["signal"]: r for r in paths["cases"]}
    if [r["signal"] for r in signals] != list(outcomes):
        return None
    clean = [(a, b) for a, b in pairs if outcomes[a]["status"] != "gap" and outcomes[b]["status"] != "gap"]
    stats = {}
    for year in ("2025", "2026", ""):
        selected = [(a, b) for a, b in clean if a.startswith(year)]
        counts = []
        for j in (0, 1):
            cases = [outcomes[p[j]] for p in selected]
            counts.append(dict(n=len(cases), crossed=sum(r["observed"] for r in cases),
                               net_cents=sum(r["early"] for r in cases)))
        stats[year or "both"] = counts
    print(len(pairs), len(clean), stats)
    print(Counter(r["context"]["incoming"] for r in signals).most_common(6))
    write("chain_timing_recent_context", dict(period=PERIOD, records=signals,
                                              pairs=pairs, clean=len(clean), stats=stats))
    return replay("chain_incoming", ("base", "intact", "clear"))


if __name__ == "__main__":
    print(run())
