"""Serial and rolling project-account tests for risk sizing and multi-order groups."""
import json
from collections import Counter
from datetime import timedelta
from multiprocessing import Pool

import numpy as np

from .m1_account_risk import INITIAL
from .m1_accounts import DAILY, FLOOR, TARGET, PathBook, defensive, floor, limited, local, reset_if_due, timed_fill
from .m1_ea_layers import Leg, build, flatten, single, value_path
from .m1_ea_scenarios import context, references, signals
from .m1_fixed_clock import read, write
from .m1_lot_size import summary
from .m1_market import parse_start
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_recover31 import paired
from .m1_window_ceiling import rolling, opportunity


NAME = "ea_sizing_v2_recent_"
RATES = (20, 50, 100, 200)  # basis points of realized balance
FAMILIES = ("base", "trend", "grid", "tight", "basket")
COSTS = (0, 20, 40)


def modes(kind, rates=RATES):
    if kind == "basket":
        return ["basket5", "basket10", "basket20"]
    return (["fixed"] if kind == "base" else [])+[kind+str(r) for r in rates]


def sizing(mode, balance, budget):
    if mode == "fixed":
        return 20
    if mode.startswith("basket"):
        # One ounce per $20k, $10k or $5k. Do not round fractional ounces upward.
        return balance*int(mode[6:])//INITIAL
    rate = int(mode.lstrip("abcdefghijklmnopqrstuvwxyz"))
    return balance*rate//(10000*budget)


def priced(day, group, unit, cost):
    # Only the split grids require integer apportionment per level.
    scale = 1 if group.label in ("grid", "tight") else unit
    key = cost, unit//scale
    if key not in group.cache:
        group.cache[key] = value_path(day, group.exposure(key[1]), cost)
    return group.cache[key], scale


class Book(PathBook):
    def __init__(self, now, mode, cost=0, log=False):
        super().__init__(now)
        self.mode, self.cost = mode, cost
        self.log = [] if log else None
        self.worst = self.gaps = 0
        self.skipped, self.crossings = [], []
        self.sizes = Counter()
        self.peak_gross = self.peak_net = 0

    def apply(self, day, path, scale, opening, label, unit, target=False):
        r = self.risk
        before = r.balance
        q = day.q
        i = path.legs[0][0].i
        j = i+len(path.low)-1
        low = before+scale*path.bottom
        loss = opening-low
        if path.crossing:
            k = path.crossing
            loss = max(opening-before-scale*int(path.low[:k].min()),
                       scale*int(path.prior[k]-path.low[k:].min()))
            self.crossings.append((q.stamps[i+k-1], q.stamps[i+k]))
        self.worst = max(self.worst, loss)
        self.gaps += path.gaps
        r.minimum = min(r.minimum, low)
        r.daily_loss = max(r.daily_loss, opening-low)
        r.possible_dd = max(r.possible_dd, scale*path.dd, r.possible_peak-low)
        r.possible_peak = max(r.possible_peak, before+scale*path.peak)
        r.balance += scale*path.cash
        r.trades += 1
        self.opened.add(local(q.stamps[i]))
        if label != "micro":
            self.sizes[unit] += 1
            self.peak_gross = max(self.peak_gross, path.gross*scale)
            self.peak_net = max(self.peak_net, path.net*scale)
        if self.log is not None:
            legs = [[q.stamps[t.i], q.stamps[t.j], t.side, amount*scale, t.entry,
                     t.raw-t.side*10, t.pnl(self.cost)*amount*scale] for t, amount in path.legs]
            self.log.append(dict(account=self.start.isoformat(), label=label, entry=q.stamps[i],
                exit=q.stamps[j], unit=unit, gross=path.gross*scale, net=path.net*scale,
                low=low, pnl=r.balance-before, balance=r.balance, legs=legs, target=target))
        if low < FLOOR or loss > DAILY or opening-low > DAILY:
            return "failed_total" if low < FLOOR else "failed_daily"
        return None

    def step(self, day, now, pair, cache):
        if now.date() < self.start.date():
            return True
        reset_if_due(self, now)
        r, stamps = self.risk, day.q.stamps
        opening = r.balance
        end, breach = None, None
        if self.finishing:
            if pair:
                t = pair[0].legs[0]
                if local(stamps[t.i]) not in self.opened:
                    f = timed_fill(day, t.i, t.side, 10+self.cost//2)
                    if not f or local(f["entry"]) != local(f["exit"]):
                        return False
                    end = f["exit_index"]
                    tr = Leg(t.i, t.side, f["price"], end, f["fill"]+t.side*10)
                    path = value_path(day, [(tr, 1)], self.cost)
                    breach = self.apply(day, path, 1, opening, "micro", 1)
                    self.micro.append(dict(f, account=self.start.isoformat(), opening=opening,
                                          balance=r.balance, days=len(self.opened)))
                    if len(self.opened) >= self.required:
                        self.finishing = False
        else:
            for g in pair:
                if end is not None and g.start <= end:
                    continue
                unit = sizing(self.mode, r.balance, g.budget)
                # The budget uses declared maximum layers, never the future number filled.
                if unit < 1 or r.balance-unit*(g.budget+self.cost*g.reserve_units) < floor(opening):
                    self.skipped.append(stamps[g.start])
                    # Only the frozen strategy's retries depend on an earlier stop.
                    if g.label == "base" and day.times[g.start] >= 360:
                        break
                    continue
                path, scale = priced(day, g, unit, self.cost)
                trigger = path.highest*scale >= TARGET-r.balance
                if trigger:
                    at = g.start+int(np.argmax(path.marks*scale >= TARGET-r.balance))+1
                    path = value_path(day, flatten(day, path.legs, at), self.cost)
                end = g.start+len(path.low)-1
                breach = self.apply(day, path, scale, opening, g.label, unit, trigger)
                if breach or trigger or r.balance >= TARGET or end >= day.cutoff:
                    break
        self.daily[day.date] = r.balance-opening
        if breach:
            self.finish(parse_start(stamps[end]), breach)
        elif r.balance >= TARGET and not self.finishing and end is not None:
            self.finish(parse_start(stamps[end]), "target_reached")
        return True


def replay(kind, *, builder=build, output=NAME, rates=RATES):
    names, days = modes(kind, rates), sessions()
    source = read("base_recent_plans")
    refs = references() if kind != "base" else None
    begin = parse_start(PERIOD[2])
    books = {(m, i, c): Book(begin+timedelta(days=i), m, c, log=i == c == 0)
             for m in names for i in range(14) for c in COSTS}
    guard = {}
    def planner(day, base, _, choices):
        nonlocal guard
        if kind == "base":
            full = tuple(single(t, "base") for t in base)
            reduced = (single(limited(day, base)[0], "base"),)
        else:
            ctx = context(day, refs)
            raw = signals(day, ctx)["grid" if kind == "tight" else kind]
            full, reduced = builder(day, raw, kind, ctx[0])
        guard = dict.fromkeys(names, reduced)
        now = parse_start(day.date)
        for b in books.values():
            if now.date() < b.start.date():
                continue
            reset_if_due(b, now)
            seq = reduced if b.finishing or defensive(b, now) else full
            if not b.step(day, now, seq, {}):
                return None
        return dict.fromkeys(names, full)

    windows = rolling(((days[d], row) for d, row in source.items()), modes=names, planner=planner,
                      book_factory=Book, regular_plan=lambda *args: guard)
    if not windows:
        return None
    last = parse_start(days[max(days)].last)
    ref = read("base_recent_books")
    stats, ledgers, logs = {}, {}, {}
    for (m, offset, cost), b in books.items():
        b.finish(last, "pending")
        key, control = f"{m}-{offset}-{cost}", ref[f"base-{offset}-{cost}"]
        ledger = [*b.record(), b.peaks, b.daily]
        if m == "fixed" and json.loads(json.dumps(ledger, default=int)) != control:
            print("Frozen discrepancy", key, [j for j, part in enumerate(
                json.loads(json.dumps(ledger, default=int))) if part != control[j]], flush=True)
            return None
        if (sum(b.daily.values()) != sum(a[3] for a in b.accounts) or
                any(a[2] == "target_reached" and (a[3] < TARGET-INITIAL or n < 4)
                    for a, n in zip(b.accounts, b.counts, strict=True))):
            return None
        ledgers[key] = ledger
        sizes = sorted(b.sizes.elements())
        stats[key] = dict(summary(b), **paired(control[-1], b.daily),
            violations=sum(a[2] in ("failed_daily", "failed_total") for a in b.accounts),
            sizes=[sizes[0], sizes[len(sizes)//2], sizes[-1]] if sizes else [],
            gross=b.peak_gross, net_oz=b.peak_net)
        if b.log is not None:
            if not sizes or sum(t["pnl"] for t in b.log) != sum(b.daily.values()):
                return None
            logs[m] = b.log
            stats[key]["windows"] = opportunity(windows[m])[:3]
            print(m, stats[key]["passed"], stats[key]["net"], stats[key]["violations"],
                  stats[key]["sizes"], b.peak_gross, flush=True)
    if kind == "base" and json.loads(json.dumps(windows["fixed"])) != read("base_recent_windows"):
        return None
    for tag, value in (("stats", stats), ("books", ledgers), ("logs", logs), ("windows", windows)):
        write(output+kind+"_"+tag, value)
    return kind


if __name__ == "__main__":
    with Pool(5) as pool:
        print(pool.map(replay, FAMILIES))
