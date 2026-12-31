import unittest

import numpy as np

from strategies.m1_activity_clock import quota, scan, side_for
from strategies.m1_exposure_union import classify, legs
from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_pass_capacity import unlimited
from strategies.m1_walk_direction import Online, action, consensus, directions, dot_at, features, plans
from strategies.m1_walk_policy import path, policy


def session(n=400):
    stamps = [f"2025-03-03T{1+i//60:02d}:{i%60:02d}:00+00:00" for i in range(n)]
    v = 300000+np.arange(n)*2
    q = QuoteBlock(stamps, v.copy(), v+20, v-20, v+np.arange(n)%11-5, np.full(n, 20))
    return Day("2025-03-03", q, np.arange(n)+60, n-1, stamps[-1])


class WalkTest(unittest.TestCase):
    def test_hindsight_attribution_reconciles_with_independent_total(self):
        rng = np.random.default_rng(12)
        for _ in range(40):
            b = rng.integers(2000, 2700, 35)
            a = b+rng.integers(60, 125, len(b))
            paths = legs(a, b)
            self.assertTrue(all(i < j and n > 0 for i, j, _, n in paths))
            self.assertTrue(all(t[1] <= u[0] for t, u in zip(paths, paths[1:])))
            self.assertEqual(sum(t[-1] for t in paths), unlimited(a, b))

    def test_position_must_already_be_open_at_leg_start(self):
        end = {1: [0, 2, 3, 7], -1: [0, 4, 4, 4]}
        self.assertEqual(classify(end, 0, 1, 1), "idle")
        self.assertEqual(classify(end, 1, 3, 1), "early_exit")
        self.assertEqual(classify(end, 2, 4, -1), "through")
        self.assertEqual(classify(end, 1, 2, 1), "through")
        self.assertEqual(classify(end, 3, 6, -1), "early_exit")
        end[-1][3] = 3
        self.assertEqual(classify(end, 3, 6, -1), "opposite_only")

    def test_features_end_before_fill_and_rewarm_after_gap(self):
        d = session()
        x, _, allowed = features(d)
        self.assertFalse(allowed[13])
        self.assertTrue(allowed[14])
        for k in (15, 60, 121, 251):
            np.testing.assert_allclose(x[k-1], dot_at(prefix(d, k)))
        d.q.close[110:] += 200000
        np.testing.assert_allclose(features(d)[0][:110], x[:110])
        d.times[110:] += 5
        x, _, ok = features(d)
        self.assertFalse(ok[109:124].any())
        self.assertTrue(ok[124])
        np.testing.assert_allclose(x[124], dot_at(prefix(d, 125)))

    def test_training_after_day_close_only_and_split_second_target(self):
        d = session(50)
        model = Online(True)
        self.assertIsNone(model.weights())
        for i in range(10):
            row = d._replace(date=f"2025-03-{i+1:02d}")
            self.assertTrue(model.learn(row, features(row)))
            self.assertFalse(model.learn(row, features(row)))
        self.assertTrue(np.all(model.weights()[:, :, 1] == 0))
        self.assertTrue(np.any(model.weights()[:, :, 0] != 0))

    def test_consensus_includes_cost_and_two_training_sets(self):
        pred = np.array([[[61, -65], [60, 100]], [[62, -70], [83, -200]]])
        self.assertEqual(consensus(pred, 60).tolist(), [[1, -1], [0, 0]])
        self.assertEqual(action("quick", -1, 1), -1)
        self.assertEqual(action("slow", -1, 1), 1)
        self.assertEqual(action("agree", -1, 1), 0)

    def test_lag_uses_preceding_hour_only_and_resets_at_gap(self):
        d = session()
        x, scale, allowed = features(d)
        x[:] = 0
        x[14, 0] = 1
        w = np.ones((2, x.shape[1], 2))
        states = directions(d, (x, scale, allowed), w, "lag")
        self.assertEqual(np.flatnonzero(states[:, 1]).tolist(), [75])
        d.times[40:] += 2
        states = directions(d, (x, scale, allowed), w, "lag")
        self.assertFalse(states[:, 1].any())

    def test_order_not_reversed_at_the_exit_open(self):
        d = session(40)
        rows = [[k, s, s, d.q.stamps[k-1]] for k, s in [(15, 1), (19, -1), (22, 0), (24, 1)]]
        out = plans(d, rows, "agree")
        self.assertEqual([(t[0], t[4]) for t in out], [(15, 19), (24, 39)])
        self.assertFalse(plans(d, rows, "quick"))

    def test_wait_has_value_when_the_first_and_second_period_disagree(self):
        p = np.array([[[35., 35.], [-20., 120.], [100., -90.], [100., 20.]],
                      [[35., 35.], [-20., 120.], [100., -90.], [-10., -60.]]])
        decisions = policy(p, np.full(4, 60), "worst")
        self.assertEqual(decisions[:, 0].tolist(), [1, 0, 1, 0])
        self.assertEqual(decisions[0, 1], 1)
        self.assertEqual(decisions[0, 2], 0)
        d = session(12)
        seq = path(d, [[1, 1, 0], [-1, 0, -1], [-1, 0, -1]]+[[0, 1, -1]]*7)
        self.assertEqual([(t[0], t[1], t[4]) for t in seq], [(1, 1, 2), (3, -1, 11)])

    def test_activity_uses_unsplit_bars_and_ignores_pending_fill(self):
        d = session(90)
        self.assertEqual(quota(np.array([10, 11, 11])), 640)
        weights = np.full(89, 8)
        rows = scan(d, weights, 21)
        self.assertEqual(rows[0]["k"], 3)
        self.assertEqual(rows[1]["start"], 3)
        self.assertEqual(scan(prefix(d, 15), weights[:15], 21), rows[:5])
        self.assertEqual(rows[4]["prior"], 1)
        d.times[2:] += 5
        self.assertEqual(scan(d, weights, 21)[0]["k"], 5)
        row = dict(price=1, location=-1, prior=-1)
        self.assertEqual([side_for(row, m) for m in ("price", "location", "prior", "same")],
                         [1, -1, -1, 0])


if __name__ == "__main__":
    unittest.main()
