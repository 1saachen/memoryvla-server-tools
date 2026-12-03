from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from rlbench_buttons.eval_closed_sequences import (
    classify_presses, returned_after_first, returned_after_second, summarize_cases,
)
from rlbench_buttons.export_closed_sequences import encode_episode, select_singles


class TwoButtonPipelineTest(unittest.TestCase):
    def test_balanced_single_selection_uses_action_counts(self):
        groups = {i: [(Path(f"{i}-{j}"), size) for j, size in enumerate([50, 60, 70, 80])]
                  for i in range(3)}
        first = select_singles(groups, two_frames=1600)
        self.assertEqual(first, select_singles(groups, two_frames=1600))
        self.assertEqual(len(first) % 3, 0)
        self.assertEqual(len({p for p, _ in first}), len(first))
        self.assertEqual(len({sum(p.name.startswith(str(i)) for p, _ in first) for i in range(3)}), 1)
        single = sum(n for _, n in first)
        self.assertTrue(0.20 <= single / (single + 1600) <= 0.25)

    def test_first_and_second_require_separate_ordered_presses(self):
        self.assertEqual(classify_presses((0, 2), [(10, 0), (25, 2)]), (True, True))
        self.assertEqual(classify_presses((0, 2), [(10, 0), (10, 2)]), (False, False))
        self.assertEqual(classify_presses((0, 2), [(10, 0), (25, 1), (30, 2)]), (True, False))
        self.assertEqual(classify_presses((0,), [(10, 0)]), (True, True))

    def test_export_keeps_continuous_episode_and_rejects_opening(self):
        frames = dict(
            action=np.zeros((16, 7), np.float32), image=np.zeros((17, 224, 224, 3), np.uint8),
            pose=np.zeros((17, 7), np.float32), gripper_closed=np.ones((17, 1), np.float32),
            gripper_open_fraction=np.zeros(17), sim_ticks=np.arange(17) * 2,
            order=[0, 1], press_events=[[8, 0], [31, 1]], terminal_displacement_mm=[0, 4, 0],
            home_indices=[0, 8], press_indices=[4, 16], instruction="Press the blue button, then the green button.",
        )
        builder = SimpleNamespace(_encode=lambda key, frames, pose, closed, actions, prompt:
                                  (len(frames), len(actions), prompt))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "pair0_episode00000.npz"
            np.savez(path, **frames)
            self.assertEqual(encode_episode(builder, path, 2, 16),
                             ("buttons2_pair0_episode00000", (17, 16, str(frames["instruction"]))))
            frames["gripper_open_fraction"][0] = 1
            np.savez(path, **frames)
            with self.assertRaisesRegex(ValueError, "closed-gripper"):
                encode_episode(builder, path, 2, 16)

    def test_return_modes_export_contiguous_observations_with_matching_instructions(self):
        frames = dict(
            action=np.zeros((48, 7), np.float32), image=np.zeros((49, 224, 224, 3), np.uint8),
            pose=np.zeros((49, 7), np.float32), gripper_closed=np.ones((49, 1), np.float32),
            gripper_open_fraction=np.zeros(49), sim_ticks=np.arange(49) * 2,
            order=[0, 1], press_events=[[22, 0], [80, 1]], terminal_displacement_mm=[0, 0, 0],
            home_indices=[0, 29, 48], press_indices=[11, 40],
            instruction="Press the blue button and return to the starting position. "
                        "Then press the green button and return to the starting position again.",
        )
        frames["pose"][:, 6] = 1
        frames["pose"][11:29, 2] = -0.4
        frames["pose"][29:36, 2] = [-0.011, -0.006, -0.003, -0.001, -0.002, -0.004, -0.008]
        frames["pose"][36:48, 2] = -0.4
        builder = SimpleNamespace(_encode=lambda key, frames, pose, closed, actions, prompt:
                                  dict(lengths=(len(frames), len(actions)), prompt=prompt, episode_metadata={}))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "pair0_episode00000.npz"
            np.savez(path, **frames)
            key, two = encode_episode(builder, path, 2, 48, press_and_return=True)
            self.assertEqual(key, "buttons2_pair0_episode00000")
            self.assertEqual(two["lengths"], (49, 48))
            self.assertEqual(two["prompt"], frames["instruction"])
            self.assertEqual(two["episode_metadata"]["return_indices"].tolist(), [32, 48])
            key, single = encode_episode(builder, path, 2, 48, press_and_return=True, return_prefix=True)
            self.assertEqual(key, "buttons1_pair0_episode00000")
            self.assertEqual(single["lengths"], (33, 32))
            self.assertEqual(single["prompt"], "Press the blue button, then return to the starting position.")
            self.assertEqual(single["episode_metadata"]["return_indices"].tolist(), [32])
            frames["terminal_displacement_mm"][1] = 4
            np.savez(path, **frames)
            with self.assertRaisesRegex(ValueError, "both buttons released"):
                encode_episode(builder, path, 2, 48, press_and_return=True)
            frames["terminal_displacement_mm"][1] = 0
            frames["pose"][29:36, 2] = -0.05
            np.savez(path, **frames)
            with self.assertRaisesRegex(ValueError, "starting position"):
                encode_episode(builder, path, 2, 48, press_and_return=True, return_prefix=True)

    def test_return_must_be_after_first_press_and_before_second(self):
        self.assertTrue(returned_after_first([(10, 0)], 11))
        self.assertTrue(returned_after_first([(10, 0), (26, 1)], 25))
        self.assertFalse(returned_after_first([(10, 0), (26, 1)], 26))
        self.assertFalse(returned_after_first([(10, 0)], None))
        self.assertFalse(returned_after_second([(10, 0), (26, 1)], None))
        self.assertFalse(returned_after_second([(10, 0), (26, 1)], 26))
        self.assertTrue(returned_after_second([(10, 0), (26, 1)], 27))

    def test_exports_a_standalone_single_return_as_one_complete_stage(self):
        pose = np.zeros((33, 7), dtype=np.float32)
        pose[:, 6] = 1
        pose[10:32, 2] = -0.4
        prompt = "Press the green button, then return to the starting position."
        frames = dict(action=np.zeros((32, 7), np.float32), image=np.zeros((33, 224, 224, 3), np.uint8),
                      pose=pose, gripper_closed=np.ones((33, 1)), gripper_open_fraction=np.zeros(33),
                      sim_ticks=np.arange(33), order=[1], press_events=[[10, 1]], press_indices=[10],
                      home_indices=[0, 32], terminal_displacement_mm=[0, 0, 0], instruction=prompt)
        builder = SimpleNamespace(_encode=lambda key, frames, pose, closed, actions, prompt:
                                  dict(lengths=(len(frames), len(actions)), prompt=prompt, episode_metadata={}))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "replay_order2_episode00000.npz"
            np.savez(path, **frames)
            key, episode = encode_episode(builder, path, 1, 32, press_and_return=True)
            self.assertEqual(key, "buttons1_replay_order2_episode00000")
            self.assertEqual(episode["lengths"], (33, 32))
            self.assertEqual(episode["prompt"], prompt)
            self.assertEqual(episode["episode_metadata"]["return_indices"].tolist(), [32])

    def test_reports_conditional_second_and_matched_second_pairs(self):
        rows = [
            dict(layout_seed=10, target=target, first_correct=first, success=full,
                 returned_home=full, end_reason="success" if full else "wrong_press")
            for target, first, full in [([0, 1], True, True), ([0, 2], True, True),
                                         ([1, 0], True, False), ([1, 2], False, False)]
        ]
        summary = summarize_cases(rows, two_button=True)
        self.assertEqual(summary["first_correct"], 3)
        self.assertEqual(summary["second_correct_given_first_pct"], 100 * 2 / 3)
        self.assertEqual(summary["paired_second_choices"], {"both_correct": 1, "both_first_correct": 1, "pairs": 2})
