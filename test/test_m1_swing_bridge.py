import unittest
from types import SimpleNamespace

import numpy as np

from strategies.m1_bridge_trade import MODES, placement, planner, reversals, shape, signal
from strategies.m1_swing_bridge import barriers
from strategies.m1_swing_coverage import coverage, summarize


def example():
    close = np.array([10000, 10100, 10180, 10140, 10060, 9700, 9710, 9720])
    op = np.r_[close[0], close[:-1]]
    q = SimpleNamespace(op=op, close=close, high=np.maximum(op, close),
                        low=np.minimum(op, close), spread=np.full(len(op), 20),
                        stamps=list("abcdefgh"))
    day = SimpleNamespace(date="sample", q=q, cutoff=7, times=np.arange(len(op)))
    return day, {"b": (100, 1, 0, 0), "e": (100, -1, 1, 1)}


class BridgeTests(unittest.TestCase):
    def test_mirror_and_order_of_progress(self):
        op = np.full(4, 1000)
        path = np.array([1000, 1080, 1040, 960])
        r = shape(op, path, 0, 3, 1, 100)
        self.assertEqual((r["area2"], r["peak"], r["endpoint"]), (320, 80, -40))
        self.assertAlmostEqual(r["area"], 8/15)
        self.assertEqual(shape(op, 2000-path, 0, 3, -1, 100), r)
        path[1] = 990
        self.assertLess(shape(op, path, 0, 3, 1, 100)["area"], r["area"])
        self.assertEqual(shape(op, path, 0, 1, 1, 100)["area2"], 0)

    def test_original_hit_or_gap_resets_pair(self):
        day, _ = example()
        q = day.q
        for boundary in (10500, 9700):
            close = q.close.copy()
            close[3] = boundary
            self.assertIsNone(shape(q.op, close, 1, 4, 1, 100))
        day.times[3:] += 1
        self.assertEqual(list(reversals(q.op[:5], q.close[:5], day.times[:5], 100)), [])

    def test_known_context_and_flat_at_close(self):
        day, ctx = example()
        r = signal(day, day.cutoff, (), ctx)
        self.assertEqual((r["a"], r["b"], r["side"]), (1, 4, 1))
        self.assertIsNone(signal(day, 4, (), ctx))
        self.assertEqual(signal(day, 5, (), ctx), r)
        self.assertIsNone(signal(day, 5, [(1, 1, 0, 0, 5)], ctx))
        self.assertEqual(signal(day, 5, [(1, 1, 0, 0, 4)], ctx), r)
        self.assertIsNone(signal(day, 5, (), dict(ctx, e=(100, -1, 1, -1))))
        self.assertIs(signal(day, 5, (), {"b": ctx["b"]}), False)

    def test_fixed_and_symmetric_have_different_first_hits(self):
        day, ctx = example()
        q, r = day.q, signal(day, 5, (), ctx)
        q.close[5:7] = [10420, 9700]
        state, fixed, symmetric = barriers(q.op, q.close, r, "cutoff")
        self.assertEqual((state, fixed, symmetric), ("open", ("opposite", 6), ("same", 5)))
        self.assertEqual(barriers(q.op, q.close[:6], r, "gap")[1], ("gap", 5))
        self.assertEqual(barriers(q.op, q.close[:5], r, "gap"), ("no_open_gap", None, None))
        q.op[5] = 9700
        self.assertEqual(barriers(q.op, q.close, r, "cutoff"), ("past_boundary", None, None))
        self.assertIsNone(placement(day, r))

    def test_pending_exit_and_intrabar_stop(self):
        day, ctx = example()
        r = signal(day, 5, (), ctx)
        day.q.high[6] = 10200
        tr, reason = placement(day, r)
        self.assertEqual(tr[:6], (5, -1, 10050, 10131, 6, 9720))
        self.assertEqual(reason, "target")
        day.q.high[5] = 10111
        tr, reason = placement(day, r)
        self.assertEqual((reason, tr[4], tr[5]), ("stop", 5, 10131))

    def test_original_first_and_open_cancellation(self):
        day, ctx = example()
        run = planner({day.date: ctx})
        base = ((5, 1, 0, 0, 7),)
        info = {}
        self.assertEqual(run(day, base, info, MODES)["bridge"], base)
        self.assertEqual(info["skip"], "original_first")
        for skip in ("open_invalid", "gap", "cutoff"):
            if skip == "open_invalid":
                day.q.op[5] = 10100
            elif skip == "gap":
                day.times[5:] += 1
            else:
                day.cutoff = 5
            info = {}
            self.assertEqual(run(day, (), info, MODES)["bridge"], ())
            self.assertEqual(info["skip"], skip)

    def test_remove_blocked_regular_and_retries(self):
        day, ctx = example()
        day.times += 400
        info = {}
        base = ((6, 1, 0, 0, 6), (7, 1, 0, 0, 7))
        result = planner({day.date: ctx})(day, base, info, MODES)
        self.assertEqual(result["base"], base)
        self.assertEqual([t[0] for t in result["bridge"]], [5])
        self.assertEqual(info["removed"], ["g", "h"])

    def test_coverage_includes_both_execution_minutes(self):
        day, _ = example()
        target = dict(bar="b", hit="e", side=1, end="target")
        for start, end, side, group in (("a", "c", 1, "same"), ("c", "d", -1, "opposite"),
                                          ("f", "g", -1, "later"), ("g", "h", 1, "free")):
            row, = coverage(day, [(start, end, side)], [target])
            self.assertEqual(row["group"], group)
        day.times[5:] += 1
        row, = coverage(day, [], [target])
        self.assertEqual(row["group"], "gap")

    def test_coverage_keeps_failed_and_unavailable_starts(self):
        day, _ = example()
        signals = [dict(bar=s, side=-1, end="reversal") for s in "abfg"]
        rows = coverage(day, [("c", "d", 1)], signals)
        result = summarize(rows)
        self.assertEqual(result["starts"], dict(before=1, occupied=1, after=1, no_open=1))
        self.assertEqual(result["free_days"], 0)
