"""Forward comparison of historical analogy and distance on the same eligible occasions."""
from .m1_fixed_clock import read, write
from .m1_intraday_position import CROSSES, NAME, context, reveal, score
from .m1_intraday_profile import run as replay


LABEL = "intraday_precedent"
MODES = ("base", "all_day", "revisit", "available", "historical", "near")


class Analogy:
    """Only previous-year labels are available. Consume a match before looking at its result."""
    def __init__(self):
        self.pool = {}
        self.pairs = []

    def choose(self, key, row):
        options = []
        for old, (r, _) in self.pool.items():
            if old[:4] >= key[:4]:
                continue
            d = score(r, row)
            if d is not None:
                options.append((d, old))
        if not options:
            return {}
        d, old = min(options)
        self.pairs.append(dict(older=old, newer=key, distance2=d))
        _, previous = self.pool.pop(old)
        if previous not in ("low", "high"):
            return {}
        return dict(available=True, near=row["recovery"] > .5, historical=previous == "high")

    def __call__(self, day, events):
        result = context(day, events)
        if result is None:
            return None
        original, records = result
        eligible = {m: original.get(m, []) for m in MODES[1:]}
        for key, r in records.items():
            if r["kind"] not in CROSSES:
                continue
            if day.date[:4] == "2025":
                # No order can use any of these outcomes until 2026.
                self.pool[key] = (r, reveal(day, r)[0])
                continue
            for m, take in self.choose(key, r).items():
                if take:
                    eligible[m].append(r["j"]+1)
        return eligible, records


def run():
    model = Analogy()
    if not replay(LABEL, MODES, model):
        return None
    name = LABEL+"_recent_0_"
    if sorted(model.pairs, key=lambda r: (r["distance2"], r["newer"])) != read(NAME+"matches")["all"]:
        return None
    old, books, logs = read(NAME+"books"), read(name+"books"), read(name+"trades")
    if (any(v != old[k] for k, v in books.items() if k.startswith("revisit-")) or
            any(read(name+s)["revisit"] != read(NAME+s)["revisit"] for s in ("trades", "windows"))):
        return None
    for m in MODES[3:]:
        if ([t for t in logs[m] if t["entry"][:4] == "2025"] !=
                [t for t in logs["base"] if t["entry"][:4] == "2025"]):
            return None
    return write(name+"matches", model.pairs)


if __name__ == "__main__":
    print(run())
