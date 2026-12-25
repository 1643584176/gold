"""After the first retest resolves, compare further progress with a full reversal."""

import csv
from collections import defaultdict
from functools import partial

from .m1_drive_retest import ROOT, Response, Study, simulate, write_study
from .m1_pressure import PressureReplay
from .m1_spike_response import RECENT, START


ADDONS = ("extend", "flip", "extend_buffer", "flip_buffer", "resume_extend",
          "resume_flip", "reject_extend", "reject_flip")
RULES = ("agree", "resume", "reject", "regained", *ADDONS)


class Confirmation:
    """Freeze the retest and first decision bar, in signed cents along the drive."""

    def __init__(self, watch, stamp, high, low, direction, buffer):
        self.origin, self.test, self.first = watch.origin, watch.test, stamp
        self.side, self.direction = watch.side, direction
        self.route = "resume" if direction == watch.side else "reject"
        if self.side < 0:
            high, low = -low, -high
        self.cap = max(watch.cap, high) + buffer
        self.floor = min(watch.floor, low) - buffer
        self.peak, self.trough = watch.peak, watch.trough

    def update(self, high, low, close):
        if self.side < 0:
            high, low, close = -low, -high, -close
        self.peak, self.trough = max(self.peak, high), min(self.trough, low)
        if self.floor <= close <= self.cap:
            return None
        side, stop = ((self.side, self.trough) if close > self.cap
                      else (-self.side, self.peak))
        kind = "extend" if side == self.direction else "flip"
        return kind, (f"{self.route}_{kind}@{self.origin}", side, self.side * stop / 100)


class Detector(Response):
    def __init__(self, log=None):
        super().__init__()
        self.pending_tests = {}
        self.log_confirmation = log

    def update(self, stamp, high, low, close, moves, top, bottom, spread=0.20):
        prior = self.watch
        orders = super().update(stamp, high, low, close, moves, top, bottom, spread)
        base = orders.get("agree")
        if base:
            for rule in ADDONS:
                orders[rule] = base
        _, l, h, c = self.bars[-1]
        if "drive" in moves:
            self.pending_tests.clear()
            return orders
        first = orders.get("resume_only") or orders.get("reject_only")
        if first:
            for suffix, pad in (("", 0), ("_buffer", prior.band)):
                self.pending_tests[suffix] = Confirmation(prior, stamp, h, l, first[1], pad)
            return orders
        for suffix, state in list(self.pending_tests.items()):
            event = state.update(h, l, c)
            if not event:
                continue
            del self.pending_tests[suffix]
            kind, order = event
            if not base:
                orders[kind + suffix] = order
                if not suffix:
                    orders[state.route + "_" + kind] = order
            if self.log_confirmation:
                edges = sorted((state.side * state.floor / 100, state.side * state.cap / 100))
                self.log_confirmation.writerow((state.origin, state.side, state.test, state.first,
                                                 state.route, *edges, stamp, close, kind + suffix,
                                                 order[1], order[2], bool(base)))
        return orders


def audit_recent(folder):
    """Rebuild each new order without the entry quote, then shorten its history."""
    days = defaultdict(list)
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f:
        next(f)
        for line in f:
            if line[:10] >= RECENT:
                days[line[:10]].append(line)
    with (folder / f"m1_drive_confirmation_{RECENT}_trades.csv").open(encoding="utf-8") as f, (
        folder / "m1_drive_confirmation_audit.csv"
    ).open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("rule", "signal_utc", "source", "full_match", "prior_120_match", "net_usd"))
        for t in csv.DictReader(f):
            if t["cost"] != "normal" or not t["source"].startswith(("resume_", "reject_")):
                continue
            stamp, rule = t["signal_utc"], t["rule"]
            bars = [row for row in csv.reader(days[stamp[:10]]) if row[0] <= stamp]
            expected = (stamp, 1 if t["side"] == "long" else -1, float(t["initial_stop"]))
            checks = []
            for prefix in (bars, bars[-121:]):
                paths = simulate(prefix, (RECENT,), rules=(rule,), detector=Detector, replay=PressureReplay)
                a = paths[RECENT][0].accounts[-1]
                checks.append(a.book.pending == expected and a.source == t["source"])
            writer.writerow((rule, stamp, t["source"], *checks, t["net_usd"]))


def pair_entries(folder):
    """Match filled add-ons by the original drive, including unpaired fills."""
    with (folder / "m1_drive_confirmation_pairs.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("sample", "cost", "drive_utc", "first_entry_utc", "later_entry_utc",
                         "first_net", "later_net", "entry_disadvantage_usd"))
        for sample in (START, RECENT, "ex_march"):
            pairs = defaultdict(dict)
            with (folder / f"m1_drive_confirmation_{sample}_trades.csv").open(encoding="utf-8") as f:
                for t in csv.DictReader(f):
                    source, _, origin = t["source"].partition("@")
                    if ((t["rule"] == "resume" and source in ("held", "regained")) or
                            (t["rule"] == "resume_extend" and source == "resume_extend")):
                        pairs[t["cost"], origin][t["rule"]] = t
            for (cost, origin), trades in sorted(pairs.items()):
                first, later = trades.get("resume", {}), trades.get("resume_extend", {})
                disadvantage = ""
                if first and later:
                    side = 1 if first["side"] == "long" else -1
                    delta = float(later["entry"]) - float(first["entry"])
                    disadvantage = round(side * delta * float(first["lots"]) * 100, 2)
                writer.writerow((sample, cost, origin, first.get("entry_utc"), later.get("entry_utc"),
                                 first.get("net_usd"), later.get("net_usd"), disadvantage))


def main():
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f, (
        folder / "m1_drive_confirmation_signals.csv"
    ).open("w", encoding="utf-8", newline="") as trace:
        reader = csv.reader(f)
        next(reader)
        log = csv.writer(trace)
        log.writerow(("drive_utc", "drive_side", "test_utc", "first_utc", "route", "lower",
                      "upper", "signal_utc", "close", "rule", "side", "stop", "base_priority"))
        groups = simulate(reader, rules=RULES, detector=partial(Detector, log=log), replay=Study)
    write_study(groups, folder, "m1_drive_confirmation")
    if groups:
        audit_recent(folder)
        pair_entries(folder)


if __name__ == "__main__":
    main()
