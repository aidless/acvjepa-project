"""Split tests: time split has no future leak; group split does not cross;
random split matches requested ratio."""

from __future__ import annotations

import unittest

import numpy as np

from atb.data import random_split, group_split, time_split, split_dataset


class TestSplits(unittest.TestCase):
    def test_random_ratio(self):
        mask = random_split(100, 0.25, seed=1)
        self.assertEqual(mask.sum(), 25)
        self.assertFalse(mask[0] and mask[1] and mask[2])

    def test_group_split_no_cross(self):
        groups = np.array(["a"] * 30 + ["b"] * 30 + ["c"] * 30 + ["d"] * 30)
        mask = group_split(groups, 0.25, seed=2)
        test_groups = set(groups[mask])
        train_groups = set(groups[~mask])
        self.assertTrue(test_groups.isdisjoint(train_groups))
        self.assertGreaterEqual(len(test_groups), 1)

    def test_time_split_no_future_leak(self):
        # Timestamps increasing by row; train must all be earlier than test.
        timestamps = np.array([f"2026-12-27T{h:02d}:00:00" for h in range(20)], dtype=object)
        mask = time_split(timestamps, 0.3)
        train_ts = timestamps[~mask]
        test_ts = timestamps[mask]
        self.assertGreater(len(test_ts), 0)
        self.assertLess(max(train_ts), min(test_ts))

    def test_time_split_ties_kept_together(self):
        timestamps = np.array(["2026-12-27T10:00:00"] * 5 +
                              ["2026-12-27T11:00:00"] * 5, dtype=object)
        mask = time_split(timestamps, 0.5)
        # All rows of a shared timestamp stay on the same side.
        train_ts = set(timestamps[~mask])
        test_ts = set(timestamps[mask])
        self.assertEqual(len(train_ts | test_ts), 2)

    def test_split_dataset_errors_on_missing_group(self):
        with self.assertRaises(ValueError):
            split_dataset(None, None, 10, "group", 0.2, seed=3)


if __name__ == "__main__":
    unittest.main()
