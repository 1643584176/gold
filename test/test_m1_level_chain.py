import unittest

import numpy as np

from strategies.m1_chain_audit import best, comparison, separate
from strategies.m1_chain_context import Context, match
from strategies.m1_chain_replay import allowed, plan
from strategies.m1_chain_review import bucket, mark
from strategies.m1_chain_timing import Approach, episodes
from strategies.m1_level_chain import Levels
from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_pass_capacity import unlimited


def session(prices):
    stamps = [f"2026-01-05T06:{i:02d}:00+00:00" for i in range(len(prices))]
    values = np.array(prices, dtype=np.int64)
    q = QuoteBlock(stamps, values.copy(), values.copy(), values.copy(), values.copy(),
                   np.full(len(prices), 20))
    return Day("2026-01-05", q, np.arange(len(prices))+360, len(prices)-1, stamps[-1])


class LevelTest(unittest.TestCase):
    def test_whole_quote_recross_once_then_new_level_in_both_directions(self):
        for side in (1, -1):
            engine = Levels()
            engine.unseen[side] = [(-side*1000-100, "x", "a"), (-side*1000, "y", "b")]
            values = (1000, 1001, 980, 1002, 979, 1003, 975, 1005, 1101)
            rows = [engine.advance(p if side > 0 else 1980-p, 20, str(i))
                    for i, p in enumerate(values)]
            self.assertEqual([(r["signal"], r["kind"], r["level"]) for r in rows if r],
                             [("1", "first", 1000), ("5", "repeat", 1000),
                              ("8", "advance", 1000+side*100)])
            self.assertEqual(rows[5]["returned"], "4")
            self.assertEqual(rows[8]["prior_at"], "1")

    def test_one_close_over_several_lines_is_one_event(self):
        engine = Levels()
        engine.unseen[1] = [(-1100, "x", "a"), (-1000, "y", "b")]
        r = engine.advance(1101, 20, "c")
        self.assertEqual((r["crossed"], r["level"], r["kind"]), (2, 1100, "first"))
        self.assertFalse(engine.unseen[1])

    def test_confirmation_prefix_and_gap(self):
        day = session([10000, 10100, 10030, 10121, 9999, 10001])
        rows = Levels().scan(day)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["next_index"], r["level"]), (4, 10120))
        self.assertEqual((r["pivot"], r["confirmed"]), tuple(day.q.stamps[1:3]))
        self.assertEqual(Levels().scan(prefix(day, 4)), rows)
        day.times[3:] += 10
        self.assertEqual(Levels().scan(day), [])

    def test_no_reversal_at_same_open_or_repeated_exit(self):
        day = session([10000]*10)
        rows = [dict(signal=day.q.stamps[k-1], next_index=k, bid=10000, major=0,
                     kind=kind, side=side)
                for k, side, kind in [(1, 1, "advance"), (2, -1, "repeat"),
                                      (3, -1, "first"), (4, 1, "first")]]
        self.assertTrue(allowed("neutral", rows[0]))
        self.assertFalse(allowed("neutral", dict(rows[0], major=-1)))
        self.assertEqual(plan(day, [], "all"), ())
        self.assertEqual([(r[0], r[1], r[4]) for r in plan(day, rows, "reverse")],
                         [(1, -1, 3), (4, -1, 9)])

    def test_backward_bound_with_side_masks(self):
        rng = np.random.default_rng(10)
        for _ in range(50):
            bid = rng.integers(500, 2000, 20)
            ask = bid+rng.integers(60, 90, 20)
            flags = rng.integers(-1, 3, 20).tolist()
            self.assertEqual(best(ask.tolist(), bid.tolist(), flags), unlimited(ask, bid, flags))

    def test_nonoverlap_and_joint_week_sampling(self):
        rows = [dict(signal=f"2026-01-0{i}", net_at=f"2026-01-0{i+1}",
                     kind="repeat" if i == 3 else "advance", net="same" if i == 1 else "against")
                for i in (1, 2, 3)]
        self.assertEqual(separate(rows), [rows[0], rows[2]])
        self.assertEqual(comparison(separate(rows), 10)["band"], [100., 100.])

    def test_incoming_counts_distinct_closes_before_the_turn(self):
        for second, count in ((10101, 2), (10201, 1)):
            ctx = Context()
            ctx.unseen[1] = [(-10200, "x", "a"), (-10100, "y", "b")]
            rows = ctx.scan(session([10000, second, 10201, 10130, 10125, 10100]))
            r = next(r for r in rows if r["kind"] == "early" and r["side"] == -1)
            self.assertEqual(r["context"]["incoming"], count)
            self.assertEqual(r["context"]["room"], 130)
            self.assertEqual(allowed("clear", r), count == 2)
            self.assertFalse(allowed("intact", r))
            self.assertTrue(allowed("intact", dict(r, context=dict(incoming=0))))
            self.assertFalse(allowed("clear", dict(r, kind="wait")))

    def test_pairing_does_not_reuse_signals_or_cross_contexts(self):
        def row(i, n, major=1, room=80):
            return dict(signal=f"2025-01-0{i}", side=1,
                        context=dict(incoming=n, major=major, room=room, width=60))
        rows = [row(1, 0), row(2, 1), row(3, 3, -1), row(4, 2, room=120),
                row(5, 3), row(6, 2), row(7, 0)]
        self.assertEqual(match(rows), [["2025-01-01", "2025-01-05"],
                                      ["2025-01-07", "2025-01-06"]])

    def test_audit_controls_distance_and_hour(self):
        a = dict(signal="2025-01-04T03:00", side=1,
                 context=dict(incoming=0, major=-1, room=70, width=60))
        b = dict(signal="2025-01-04T04:01", side=1,
                 context=dict(incoming=2, major=-1, room=100, width=60))
        self.assertEqual(len(match([a, b])), 1)
        self.assertFalse(match([a, b], subdivisions=2))
        self.assertFalse(match([a, b], by_hour=True))

    def test_audit_midquote_decomposition_and_unmatched_fills(self):
        q = session([10000, 10000, 10100]).q
        q.spread[1] = 35
        self.assertEqual(mark(q, 1, 2, 1), (215, 135))
        self.assertEqual(mark(q, 1, 2, -1), (-215, 135))
        case = dict(observed=False)
        a = dict(exit="a")
        self.assertEqual(bucket(case, a, None), "early_only_no_trigger")
        self.assertEqual(bucket(dict(observed=True), a, None), "early_only_trigger")
        self.assertEqual(bucket(case, None, None), "neither")
        self.assertEqual(bucket(case, None, a), "wait_only")
        self.assertEqual(bucket(case, a, a), "same_exit")
        self.assertEqual(bucket(case, a, dict(exit="b")), "different_exit")

    def test_approach_keeps_misses_and_obeys_common_exit(self):
        for end in (10100, 10121):
            day = session([10000, 10070, 10075, end, end-65, 10000, 10000])
            def scan(d):
                e = Approach()
                e.unseen[1] = [(-10120, "old", "known")]
                return e.scan(d)
            rows = scan(day)
            self.assertEqual(rows[0]["kind"], "early")
            self.assertEqual(scan(prefix(day, 2)), rows[:1])
            paths = episodes(day, rows)
            r = paths[0]
            self.assertEqual(r["exit"], day.q.stamps[5])
            self.assertEqual(r["status"], "miss" if end < 10120 else "cross")
            self.assertEqual(r["early"], -135)
            if end > 10120:
                self.assertEqual(r["wait"], -116)
                self.assertEqual(rows[1]["start"], rows[0]["signal"])
                self.assertEqual(rows[1]["level"], 10120)
                self.assertEqual(scan(prefix(day, 4)), rows[:2])
            else:
                self.assertFalse(plan(day, rows, "wait"))
            day.times[4:] += 1
            self.assertEqual(episodes(day, rows)[0]["status"], "gap")


if __name__ == "__main__":
    unittest.main()
