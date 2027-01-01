"""P2b tests: action feature widths, unseen-category zero block, rollout length,
action-signal benefit, trajectory split non-crossing."""

from __future__ import annotations

import unittest

import numpy as np

from atb import baselines, synthetic
from atb import p2b_action_rollout as p2b


class TestP2bFeatures(unittest.TestCase):
    def setUp(self):
        self.train_actions = [
            {"name": "action_0", "tool": "tool_0", "relation_type": "r_a"},
            {"name": "action_1", "tool": "tool_1", "relation_type": "r_b"},
        ]

    def test_feature_block_widths(self):
        feat = baselines.encode_action_feature(self.train_actions, self.train_actions)
        # name vocab 2, tool vocab 2, relation vocab 2 => total 6.
        self.assertEqual(feat.shape, (2, 6))
        # Each one-hot block sums to 1 per row.
        self.assertEqual(feat[:, :2].sum(axis=1).tolist(), [1.0, 1.0])
        self.assertEqual(feat[:, 2:4].sum(axis=1).tolist(), [1.0, 1.0])
        self.assertEqual(feat[:, 4:].sum(axis=1).tolist(), [1.0, 1.0])

    def test_unseen_category_all_zero(self):
        unseen = [{"name": "action_9", "tool": "tool_9", "relation_type": "r_z"}]
        feat = baselines.encode_action_feature(unseen, self.train_actions)
        self.assertEqual(feat.shape[1], 6)
        # No vocabulary entry for the unseen action/tool/relation => all zeros.
        self.assertTrue(np.allclose(feat, 0.0))


class TestP2bRun(unittest.TestCase):
    def _run(self, mode: str):
        return p2b.run_seed(
            seed=42, n_traj=40, dim=8, horizon=3, n_actions=4, n_tools=4,
            mode=mode, test_ratio=0.25, ridge_alpha=1.0, knn_k=8, bootstrap=100)

    def test_rollout_length_and_horizons(self):
        res = self._run("random")
        self.assertEqual(len(res["rollout_curve"]), 3)
        self.assertEqual([r["horizon"] for r in res["rollout_curve"]], [1, 2, 3])
        for row in res["rollout_curve"]:
            self.assertFalse(np.isnan(row["mse"]))
            self.assertFalse(np.isnan(row["multi_hop_hit_at_5"]))

    def test_action_signal_beats_state_only(self):
        res = self._run("random")
        raw = res["single_step"]["raw_space"]
        state_mse = raw["state_only_ridge"]["mse"]
        action_mse = raw["action_ridge"]["mse"]
        self.assertLess(action_mse, state_mse)
        self.assertGreater(raw["action_ridge"]["cosine"], raw["state_only_ridge"]["cosine"])

    def test_trajectory_split_no_cross(self):
        trajs = synthetic.make_trajectories_p2b(40, 8, 3, 42)
        records = p2b._flatten(trajs)
        train, test = p2b._split_records(records, "random", 0.25, 42, 3, 3)
        train_ids = {r["trajectory_id"] for r in train}
        test_ids = {r["trajectory_id"] for r in test}
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertGreater(len(train_ids), 0)
        self.assertGreater(len(test_ids), 0)

    def test_bootstrap_unit_is_trajectory(self):
        res = self._run("random")
        boot = res["single_step"]["paired_bootstrap_trajectory"]
        self.assertEqual(boot["unit"], "trajectory")
        self.assertFalse(np.isnan(boot["ci95_low"]))
        aux = res["single_step"]["paired_bootstrap_row_auxiliary"]
        self.assertEqual(aux["unit"], "row_auxiliary")

    def test_held_out_action_action_ridge_close_to_state(self):
        res = self._run("held_out_action")
        raw = res["single_step"]["raw_space"]
        # On the held-out action the one-hot name block is all-zero; the action
        # ridge must not retain the large random-split advantage.
        self.assertLess(raw["action_ridge"]["mse"], raw["global_mean"]["mse"])
        # Degradation: action ridge MSE no longer near zero as in random split.
        self.assertGreater(raw["action_ridge"]["mse"], 0.1)


if __name__ == "__main__":
    unittest.main()
