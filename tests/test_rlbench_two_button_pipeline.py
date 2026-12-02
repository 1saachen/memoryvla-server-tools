from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from rlbench_buttons.eval_closed_sequences import classify_presses, summarize_cases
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
