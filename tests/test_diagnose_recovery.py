import unittest
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rlbench_buttons.diagnose_recovery import conditions, lateral_axis, paired_recovery, run, run_arm, summarize


class InvalidMove(Exception):
    pass


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        poses = np.zeros((17, 7))
        poses[:, 0] = np.arange(17) / 100
        poses[:, 6] = 1
        self.case = dict(order=0, poses=poses, grippers=np.zeros(16), ticks=np.arange(17),
                         press_tick=16, press_frame=16, saved_reset_rgb=np.zeros((2, 2, 3), np.uint8),
                         layout=np.array([[0.4, 0, 0], [0, 0.2, 0], [0, 0, 0]]))
        self.axis = lateral_axis(self.case)

    def rollout(self, arm, prefix, offset=0.0, *, reference=None, recover=True, event_at=None,
                fail_at=None, pixel=0, horizon=5):
        calls = []
        task = SimpleNamespace(events=[])
        pose = self.case["poses"][0].copy()
        elapsed = 0

        def observe():
            return SimpleNamespace(gripper_pose=pose.copy(), front_rgb=np.full((2, 2, 3), pixel, np.uint8))

        def predict(obs, first, seed):
            calls.append((first, seed))
            return np.array([.003, -.5 * obs.gripper_pose[1] if recover else 0., 0, 0, 0, 0, 1])

        def step(action):
            nonlocal elapsed
            self.assertEqual(action[6], 0.)
            elapsed += 1
            if elapsed == fail_at:
                raise InvalidMove("could not perform IK via Jacobian")
            pose[:3] += action[:3]
            if elapsed == event_at:
                task.events += [(elapsed, 0), (elapsed, 1)]
            return observe(), 0, False

        def command(current, target, gripper):
            return np.r_[target[:3] - current[:3], np.zeros(3), gripper]

        row = run_arm(self.case, arm, prefix, offset, self.axis, seed=47, horizon=horizon, measure_steps=3,
                      reset=observe, predict=predict, step=step, task=task, expert_command=command,
                      simulation_errors=(InvalidMove,), neutral_prefix=reference)
        return row, calls

    def test_matched_handoff_dose_and_control_subtraction(self):
        arms = conditions(self.case, 20.)
        self.assertEqual([a[1] for a in arms], [0, 8, 8, 8, 11])
        np.testing.assert_allclose(self.axis, [0., 1.])
        ref = []
        control, calls = self.rollout("middle", 8, reference=ref)
        for arm, _, shift in arms[2:4]:
            shifted, other_calls = self.rollout(arm, 8, shift, reference=ref)
            self.assertEqual(calls, other_calls)
            self.assertEqual(calls, [(True, 47)] + [(False, 47)] * 12)
            pair = paired_recovery(control, shifted, self.axis, shift, 3)
            self.assertTrue(pair["eligible"])
            self.assertTrue(pair["prefix_exact_match"])
            self.assertAlmostEqual(pair["actual_paired_offset_mm"], shift)
            self.assertAlmostEqual(pair["comparisons"]["3"]["executed_correction_vs_control_mm"], 17.5)
            unchanged, _ = self.rollout(arm, 8, shift, recover=False)
            self.assertAlmostEqual(paired_recovery(control, unchanged, self.axis, shift, 3)
                                   ["comparisons"]["3"]["executed_correction_vs_control_mm"], 0.0)

    def test_prefix_rgb_tolerance_and_actual_dose_gating(self):
        ref = []
        neutral, _ = self.rollout("middle", 8, reference=ref)
        for brightness, expected in [(1, True), (2, False)]:
            shifted, _ = self.rollout("middle_left", 8, 20, reference=ref, pixel=brightness)
            pair = paired_recovery(neutral, shifted, self.axis, 20, 3)
            self.assertFalse(pair["prefix_exact_match"])
            self.assertEqual(pair["eligible"], expected)
            self.assertEqual(shifted["reset_rgb_mad_vs_saved"], brightness)
        shifted["handoff_pose_xyz_mm"] = neutral["handoff_pose_xyz_mm"]
        self.assertFalse(paired_recovery(neutral, shifted, self.axis, 20, 3)["dose_verified"])

    def test_overshoot_further_than_control_is_not_closer(self):
        reference = []
        neutral, _ = self.rollout("middle", 8, reference=reference)
        shifted, _ = self.rollout("middle_left", 8, 20, reference=reference)
        shifted["measurements"]["3"]["executed_xy_mm"] = [9., -60.]
        pair = paired_recovery(neutral, shifted, self.axis, 20, 3)
        measurement = pair["comparisons"]["3"]
        self.assertAlmostEqual(measurement["executed_correction_vs_control_mm"], 60)
        self.assertAlmostEqual(measurement["remaining_lateral_gap_mm"], -40)
        self.assertAlmostEqual(measurement["lateral_gap_reduction_mm"], -20)
        report = summarize([neutral, shifted], [pair], 3)
        self.assertEqual(report["recovery"]["middle_left"]["times"]["3"]["closer_to_control_trajectory"], 0)

    def test_stage_and_truncated_horizon_are_explicit(self):
        short = dict(self.case, press_frame=2)
        self.assertIsNone(conditions(short, 20.)[-1][1])
        missing, calls = self.rollout("late", None)
        self.assertEqual(missing["end_reason"], "stage_unavailable")
        self.assertFalse(calls)
        baseline, _ = self.rollout("middle", 8)
        shifted, _ = self.rollout("middle_left", 8, 20, event_at=9)
        self.assertEqual(shifted["policy_steps_executed"], 1)
        self.assertEqual(shifted["end_reason"], "first_touch")
        self.assertEqual(shifted["first_touch"], ["blue", "green"])
        self.assertFalse(shifted["first_correct"])
        pair = paired_recovery(baseline, shifted, self.axis, 20, 3)
        self.assertEqual(pair["comparisons"]["3"], {"available": False})
        summary = summarize([missing, baseline, shifted], [pair], 3)
        self.assertEqual(summary["arms"]["late"]["policy_started"], 0)
        self.assertEqual(summary["recovery"]["middle_left"]["times"]["3"]["measured_pairs"], 0)

    def test_policy_failure_and_setup_failure_have_separate_counts(self):
        start, _ = self.rollout("start", 0, fail_at=2)
        self.assertEqual(start["end_reason"], "policy_error")
        self.assertEqual(len(start["policy_xyz_mm"]), 2)
        self.assertEqual(start["policy_steps_attempted"], 2)
        self.assertEqual(start["policy_steps_executed"], 1)
        setup, _ = self.rollout("middle", 8, fail_at=2)
        self.assertFalse(setup["policy_started"])
        self.assertEqual(setup["end_reason"], "expert_prefix_error")
        contact, _ = self.rollout("middle", 8, event_at=2)
        self.assertEqual(contact["end_reason"], "expert_prefix_terminated")
        self.assertFalse(contact["first_correct"])
        summary = summarize([start, setup, contact], [], 3)["arms"]
        self.assertEqual(summary["start"]["jacobian_ik_before_first_touch"], 1)
        self.assertEqual(summary["middle"]["jacobian_ik_before_first_touch"], 0)

    def test_normal_entry_writes_same_case_across_five_arms(self):
        case = self.case
        pose = case["poses"][0].copy()
        task = SimpleNamespace(events=[])
        env_task = SimpleNamespace(_task=task, set_variation=lambda index: None, get_demos=lambda *a, **kw: [None])
        env = SimpleNamespace(launch=lambda: None, shutdown=lambda: None, get_task=lambda task_type: env_task)

        def observe():
            return SimpleNamespace(gripper_pose=pose.copy(), front_rgb=case["saved_reset_rgb"])

        def restore(*args):
            pose[:] = case["poses"][0]
            return ["saved instruction"], observe()

        def apply_delta(task_env, action):
            pose[:3] += action[:3]
            return observe(), 0, False

        deps = {
            "collect": SimpleNamespace(PushButtons=object, apply_delta=apply_delta, button_positions=lambda t: case["layout"],
                                       delta_to=lambda a, b, g: np.r_[b[:3] - a[:3], [0, 0, 0, g]],
                                       make_environment=lambda size: env),
            "demo_reset": SimpleNamespace(reset_demo=restore),
            "diagnostic_runtime": SimpleNamespace(open_policy=lambda *a, **k: nullcontext((None, {"mem_length": 256}))),
            "pyrep.errors": SimpleNamespace(ConfigurationPathError=InvalidMove, IKError=InvalidMove),
            "rlbench.backend.exceptions": SimpleNamespace(**{
                name: InvalidMove for name in ("BoundaryError", "DemoError", "InvalidActionError",
                                               "NoWaypointsError", "TaskEnvironmentError", "WaypointError")}),
        }
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, deps), patch(
                "rlbench_buttons.diagnose_recovery.request_actions", return_value=[[.001, 0, 0, 0, 0, 0, 0]]):
            root = Path(tmp)
            (root / "val").mkdir()
            # The complete saved record extends beyond the first press.
            ticks = np.arange(31)
            poses = np.repeat(case["poses"][-1:], len(ticks), axis=0)
            poses[:17] = case["poses"]
            np.savez(root / "val/order0_episode00000.npz", pose=poses, action=np.zeros((30, 7)),
                     sim_ticks=ticks, press_events=[[16, 0], [22, 1], [29, 2]], order=[0, 1, 2],
                     image=np.zeros((31, 2, 2, 3), np.uint8), seed=8, layout=case["layout"],
                     instruction="saved instruction")
            args = SimpleNamespace(data=root, output=root / "report", split="val", layouts=1,
                                   orders=[0], policy_seeds=[7], offset_mm=20., horizon=3,
                                   measure_steps=3, checkpoint=root / "model.pt")
            run(args)
            rows = [json.loads(line) for line in (args.output / "episodes.jsonl").read_text().splitlines()]
            pairs = [json.loads(line) for line in (args.output / "pairs.jsonl").read_text().splitlines()]
            summary = json.loads((args.output / "summary.json").read_text())
            self.assertEqual([row["prefix_steps"] for row in rows], [0, 8, 8, 8, 11])
            self.assertTrue(all(row["layout_seed"] == 8 and row["policy_seed"] == 7 for row in rows))
            self.assertEqual(len(rows[0]["policy_xyz_mm"]), 4)
            self.assertTrue(all(pair["eligible"] for pair in pairs))
            self.assertEqual(summary["arms"]["middle_left"]["planned"], 1)
            self.assertEqual(summary["recovery"]["middle_left"]["times"]["3"]["measured_pairs"], 1)


if __name__ == "__main__":
    unittest.main()
