import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_ftmo_adaptive import AdaptiveStudy, Environment, Response, permit


START = datetime(2026, 1, 5, 8, tzinfo=timezone.utc)
DAY = START.date().isoformat()


def bar(i, op=100, close=100, high=101, low=99):
    return ((START + timedelta(minutes=i)).isoformat(), op, high, low, close, 0.20, 0.20, None, False, None)


def advance(study, common, state, side=0):
    study.state = state
    study.tight = (105, 95)
    frame = common, DAY, 540, True, 1005, {}, {}, (110, 90), study.tight, 0
    study.advance(frame, side, "fast" if side else None)


class AdaptiveTest(unittest.TestCase):
    def test_thresholds_exclude_current_day_and_reset_after_gap(self):
        env = Environment()
        for day in range(21):
            for i in range(31):
                t = START + timedelta(days=day, minutes=i)
                state = env.update(t.isoformat(), t.date().isoformat(), 100 + (i % 2 if day < 20 else i))
            if day < 20:
                self.assertEqual(state, "unknown")
        self.assertEqual(state, "up")
        self.assertEqual(env.high, 0)
        self.assertEqual(len(env.days), 20)
        self.assertEqual(env.update((t + timedelta(minutes=2)).isoformat(), t.date().isoformat(), 90),
                         "unknown")
        self.assertEqual(env.high, 0)

    def test_mirror_entry_rules_and_fallback(self):
        for side, trend in ((1, "up"), (-1, "down")):
            self.assertTrue(permit(trend, side, "fast"))
            self.assertFalse(permit(trend, -side, "rejection"))
            self.assertFalse(permit("range", side, "trend"))
            self.assertTrue(permit("range", side, "rejection"))
            self.assertTrue(permit("unknown", side, "fast"))

    def test_opposition_at_close_only_exits_on_next_open(self):
        for side, opposite in ((1, "down"), (-1, "up")):
            s = AdaptiveStudy("regime_exit", False, 20, DAY)
            advance(s, bar(0), "mixed", side)
            advance(s, bar(1), opposite)
            a = s.chain.accounts[0]
            self.assertTrue(a.book.side)
            advance(s, bar(2, op=101, high=120, low=80), "mixed", -side)
            self.assertFalse(a.book.pending)
            self.assertAlmostEqual(a.book.trades[0].exit, 100.95 if side > 0 else 101.25)
            self.assertEqual(s.chain.planned_exits[bar(2)[0]], "opposed")

    def test_range_stop_only_applies_from_following_bar(self):
        s = AdaptiveStudy("regime_exit", False, 20, DAY)
        advance(s, bar(0), "mixed", 1)
        advance(s, bar(1, high=114, low=93, close=113), "range")
        b = s.chain.accounts[0].book
        self.assertEqual(b.stop, 95)
        self.assertTrue(b.side)
        advance(s, bar(2, low=94), "up")
        self.assertAlmostEqual(b.trades[0].exit, 94.95)

    def test_response_matures_after_thirty_closes_and_uses_next_open(self):
        for side in (1, -1):
            env, model = Environment(), Response()
            for i in range(61):
                c = bar(i, op=101 if i == 31 else 100, close=101 if i == 60 else 100)
                env.update(c[0], DAY, c[4])
                model.update(env, c, 1005, 540 + i)
                if i == 30:
                    model.decide(env, "range", side, "fast")
                if i < 60:
                    self.assertFalse(model.history["fast", "range"])
            prior = model.history["fast", "range"]
            self.assertEqual(prior[0][0], bar(60)[0])
            self.assertAlmostEqual(prior[0][1], -1)
            prior.extend([prior[0]] * 19)
            self.assertFalse(model.decide(env, "range", side, "fast")[0])
            self.assertEqual(len(model.pending), 1)
            self.assertFalse(model.history["rejection", "range"])

    def test_gap_and_cutoff_discard_unfinished_examples(self):
        for i, minute in ((32, 572), (31, 1005)):
            env, model = Environment(), Response()
            env.update(bar(30)[0], DAY, 100)
            model.decide(env, "mixed", 1, "fast")
            env.update(bar(i)[0], DAY, 100)
            model.update(env, bar(i), 1005, minute)
            self.assertFalse(model.pending)
            self.assertFalse(model.history["fast", "mixed"])
