"""Walk-forward early exits at the first adverse turn of a regular position."""
from .m1_execution import cut, net
from .m1_hold_value import diagnose, extension, first_turn, read
from .m1_idle_swing import sessions
from .m1_market import ROOT, save
from .m1_recover31 import replay, report
from .m1_window_ceiling import disjoint, opportunity, rolling


MODES = ("base", "hold")


def decisions(rows):
    selected = {}
    for r in rows:
        if r["status"] != "turn":
            continue
        score = r["predictions"]["day"].get("full")
        if score is not None and score < 0:
            selected[r["entry"]] = (r["bar"], r["unit"], score)
    return selected


def planner(selected):
    def alternatives(day, base, info, choices):
        plans = dict.fromkeys(choices, base)
        q = day.q
        for n, tr in enumerate(base):
            i, side = tr[:2]
            entry = q.stamps[i]
            if entry not in selected:
                continue
            bar, unit, score = selected[entry]
            k = q.stamps.index(bar)+1
            if not i < k <= tr[4] or day.times[i] < 360:
                return None
            if first_turn(q.close[i:k], day.times[i:k], q.op[i], side, unit)[:2] != ("turn", k-i-1):
                return None
            if extension(tr, k) != "changed":
                continue
            early = cut(tr, k)
            plans["hold"] = (*base[:n], early)
            info.update(entry=entry, signal=bar, expected=score, exit=q.stamps[k],
                        original=q.stamps[tr[4]], net=net(early), prior=net(tr),
                        cancelled=[q.stamps[t[0]] for t in base[n+1:]])
            break
        return plans
    return alternatives


def attribution(data):
    actual, earlier, skipped = [], [], []
    fills = data["checks"]["hold"]["fills"]
    for date, event in data["events"].items():
        fill = fills.get(date)
        if not fill:
            skipped.append(date)
        elif fill["exit"] == event["exit"] and fill["pnl"] == event["net"]:
            actual.append(date)
        elif fill["exit"] < event["exit"]:
            earlier.append(date)
        else:
            skipped.append(date)
    return dict(actual=actual, earlier=earlier, other=skipped)


def main():
    study = read("hold_value")
    variants = planner(decisions(study["rows"]))
    summary = {}
    for name, records, start in (("hold_exit", sessions(), "2020-01-01"),
                                 ("hold_exit_early", sessions(ROOT/"swing_competing_early_plans.json"),
                                  "2017-01-01")):
        if not replay(records, name, start, modes=MODES, variants=variants):
            print("Account audit failed", name)
            return
        results = report(name, MODES)
        data = read(name)
        book = read(data["accounts"][:-5])["base-0-0"]
        results.update(exits=attribution(data), timeouts=diagnose(study["days"], book))
        summary[name] = results
        print(name, results["hold"]["actual"], len(results["exits"]["actual"]), flush=True)
    save("hold_exit_summary", summary)
    windows = rolling(modes=MODES, planner=variants)
    if not windows:
        print("Window replay failed")
        return
    print(save("hold_exit_windows", windows))
    for mode, records in windows.items():
        print(mode, opportunity(records)[:3])
    wins = [r for records in windows.values() for r in records if r[2] == "target_reached"]
    print("Combined disjoint", len(disjoint(wins)))


if __name__ == "__main__":
    main()
