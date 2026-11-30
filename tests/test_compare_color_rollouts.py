import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rlbench_buttons.compare_color_rollouts import compare_runs


class ColorRolloutTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / "data"
        self.reference = self.root / "expert"
        self.recovery = self.root / "recovery"
        for path in (self.data / "val", self.reference, self.recovery):
            path.mkdir(parents=True)
        self.rows = []
        episode_ids = []
        for order_id, order, displacement_mm in [(0, [0, 1, 2], 20), (5, [2, 1, 0], 10)]:
            episode_id = f"order{order_id}_episode00000"
            episode_ids.append(episode_id)
            # Both target buttons lie to the right of the initial hand position.
            xyz = [[0., 0., 0.], [5., 0., 0.], [displacement_mm, 0., 0.]]
            np.savez(self.data / "val" / f"{episode_id}.npz", pose=np.array(xyz) / 1000,
                     layout=[[.2, 0, 0], [.1, .1, 0], [.1, 0, 0]], seed=808, order=order)
            self.rows.append(dict(split="val", arm="start", episode_id=episode_id, order_id=order_id,
                                  episode_index=0, policy_seed=7, layout_seed=808, policy_xyz_mm=xyz,
                                  reset_rgb_mad_vs_saved=0.01, policy_steps_executed=2,
                                  first_touch=None, end_reason="horizon"))
        self.case = dict(episode_index=0, episode_ids=episode_ids, orders=[0, 5], layout_seed=808,
                         status="expert_only", expert=dict(axis_xy=[1, 0], confirmed_step=2,
                                                          confirmed_displacement_projection_mm=10.))
        self.expert_report = dict(split="val", data=str(self.data / "val"), checkpoint=None,
                                  max_start_rgb_mae=1., cases=[self.case])
        recovery = dict(split="val", data_root=str(self.data), checkpoint="weights.pt", policy_seeds=[7])
        (self.recovery / "summary.json").write_text(json.dumps(recovery), encoding="utf-8")

    def compare(self):
        (self.reference / "summary.json").write_text(json.dumps(self.expert_report), encoding="utf-8")
        (self.recovery / "episodes.jsonl").write_text("\n".join(map(json.dumps, self.rows)), encoding="utf-8")
        return compare_runs(self.data, self.reference, self.recovery)["cases"][0]

    def test_matching_both_experts_on_same_side_of_start(self):
        result = self.compare()
        self.assertEqual(result["outcome"], "both_on_own_expert_side")
        self.assertEqual(result["own_target_xy_progress_mm"], [20., 10.])

    def test_positive_relative_response_does_not_establish_both_choices(self):
        self.rows[0]["policy_xyz_mm"][-1][0] = 30.
        self.rows[1]["policy_xyz_mm"][-1][0] = 21.
        result = self.compare()
        self.assertEqual(result["relative_direction"], "toward_assigned_colors")
        self.assertEqual(result["outcome"], "one_on_own_expert_side")
        self.assertEqual(result["sides"], ["own_expert_side", "other_expert_side"])

    def test_weak_response_and_an_ambiguous_side_remain_unresolved(self):
        self.rows[0]["policy_xyz_mm"][-1][0] = 10.8
        self.assertEqual(self.compare()["outcome"], "unresolved_weak_relative_response")
        self.rows[0]["policy_xyz_mm"][-1][0] = 15.2
        self.assertEqual(self.compare()["outcome"], "unresolved_near_expert_midpoint")

    def test_unmatched_reset_and_early_end_count_as_unresolved(self):
        self.rows[0]["reset_rgb_mad_vs_saved"] = 2.
        self.assertEqual(self.compare()["outcome"], "unresolved_unmatched_start_rgb")
        self.rows[0]["reset_rgb_mad_vs_saved"] = 0.
        self.rows[0]["policy_xyz_mm"][0][0] = 3.
        self.assertEqual(self.compare()["outcome"], "unresolved_unmatched_starts")
        self.rows[0]["policy_steps_executed"] = 1
        self.assertEqual(self.compare()["outcome"], "unresolved_horizon_not_reached")

    def test_missing_trial_and_no_expert_divergence_are_explicit(self):
        self.rows.pop()
        self.assertEqual(self.compare()["outcome"], "unresolved_missing_rollout")
        self.case["expert"]["confirmed_step"] = None
        self.case["status"] = "no_sustained_expert_divergence"
        self.assertEqual(self.compare()["outcome"], "unresolved_expert_reference")

    def test_mismatched_layout_or_duplicate_trial_is_rejected(self):
        self.rows[0]["layout_seed"] = 123
        with self.assertRaisesRegex(ValueError, "layout seed"):
            self.compare()
        self.rows.append(self.rows[-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.compare()


if __name__ == "__main__":
    unittest.main()
