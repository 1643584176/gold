import unittest

from strategies.m1_short_entries import EntryRule


def stamp(n):
    return f"2025-01-01T00:{n:02d}:00+00:00"


class ShortEntryTest(unittest.TestCase):
    def start(self, mode):
        rule = EntryRule(mode)
        result = rule.update(stamp(0), 102, 99, 104, (-1, 105), (-1, 105), 100)
        self.assertEqual(result, (-1, 105) if mode == "direct" else None)
        return rule

    def test_no_same_bar_retest_and_first_later_touch_only(self):
        rule = self.start("retest")
        self.assertIsNone(rule.update(stamp(1), 99.9, 98, 104, None, None, None))
        self.assertEqual(rule.update(stamp(2), 100, 99, 104, None, None, None), (-1, 105))
        self.assertEqual(rule.confirmed[stamp(2)], (stamp(0), 100, 99))
        self.assertIsNone(rule.update(stamp(3), 101, 99, 104, None, None, None))

    def test_follow_requires_first_next_close_strictly_lower(self):
        for price in (98, 99, 99.5):
            rule = self.start("follow")
            result = rule.update(stamp(1), 100, price, 104, None, None, None)
            self.assertEqual(result, (-1, 105) if price < 99 else None)
            self.assertFalse(rule.waiting)

    def test_invalidation_precedes_confirmation(self):
        for bar in [(2, 101, 99, 104, None), (1, 101, 100, 104, None),
                    (1, 101, 99, 104, (1, 90)), (1, 105, 99, 104, None),
                    (1, 101, 99, 99, None)]:
            rule = self.start("retest")
            self.assertIsNone(rule.update(stamp(bar[0]), *bar[1:], None, None))
            self.assertFalse(rule.waiting)

    def test_direct_and_unqualified_break(self):
        rule = self.start("direct")
        self.assertEqual(rule.confirmed[stamp(0)], (stamp(0), 100, 99))
        self.assertIsNone(rule.update(stamp(1), 102, 99, 104, None, None, 100))
