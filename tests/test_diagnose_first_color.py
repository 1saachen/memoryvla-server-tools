from contextlib import nullcontext
import json
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rlbench_buttons"))
import diagnose_first_color as color


def write_demo(split, order_id, *, index=0, seed=11, displacement=2.0, start_rgb=0):
    first, second, third = order = color.ORDERS[order_id]
    frames = np.zeros((11, 3, 2, 3), dtype=np.uint8)
    frames[0] = start_rgb
    frames[1:] = order_id + 12  # The source paths visibly diverge after reset.
    sign = 1 if first == 0 else -1
    x = np.arange(11) * sign * displacement / 1000.
    poses = np.zeros((11, 7))
    poses[:, 0] = x
    actions = np.zeros((10, 7))
    actions[:, 0] = np.diff(x)
    instruction = "Press the {} button, then the {} button, then the {} button.".format(
        *(color.COLORS[i] for i in order))
    path = split / f"order{order_id}_episode{index:05}.npz"
    np.savez(path, order=order, instruction=instruction, layout=[[.1, 0, 0], [0, .1, 0], [-.1, 0, 0]],
             pose=poses, image=frames, arm_joints=np.zeros((11, 7)), gripper_closed=np.ones((11, 1)),
             action=actions, seed=seed, sim_ticks=np.arange(11),
             press_events=[[8, first], [9, second], [10, third]])


class FirstColorDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data = Path(self.temp.name)
        self.val = self.data / "val"
        self.val.mkdir()
        self.out = self.data / "results"

    def run_cli(self, *extra):
        rc = color.main([str(self.data), str(self.out), "--layouts", "1", *extra])
        return rc, json.loads((self.out / "summary.json").read_text(encoding="utf-8"))

    def test_expert_control_and_both_reference_histories(self):
        write_demo(self.val, 0)
        write_demo(self.val, 5)
        calls = []

        def predict(policy, frames, prompt, seed):
            calls.append((frames.copy(), prompt, seed))
            result = np.zeros((len(frames), 7))
            result[:, 0] = 0.002 if prompt.startswith("Press the blue") else -0.002
            return result

        with patch.object(color, "open_policy", return_value=nullcontext((object(), {"mem_length": 256}))), \
                patch.object(color, "predict_frames", side_effect=predict):
            rc, report = self.run_cli("--checkpoint", "model.pt", "--policy-seeds", "7", "47")
        self.assertEqual(rc, 0)
        case = report["cases"][0]
        self.assertEqual(report["checkpoint"], str(Path("model.pt").resolve()))
        self.assertEqual(case["expert"]["divergence_step"], 2)
        self.assertEqual(case["expert"]["confirmed_step"], 4)
        self.assertAlmostEqual(case["expert"]["confirmed_displacement_projection_mm"], 16.)
        self.assertAlmostEqual(case["expert"]["confirmed_command_projection_mm"], 16.)
        self.assertEqual(case["expert"]["axis_xy"], [1, 0])
        self.assertEqual(len(calls), 8)
        for i in (0, 2, 4, 6):
            np.testing.assert_array_equal(calls[i][0], calls[i + 1][0])
            self.assertNotEqual(calls[i][1], calls[i + 1][1])
            self.assertEqual(calls[i][2], calls[i + 1][2])
        self.assertFalse(np.array_equal(calls[0][0], calls[2][0]))
        self.assertEqual(report["summary"]["compared_layouts_toward_on_both_histories_for_every_seed"], 1)

    def test_subthreshold_model_is_not_a_directional_hit(self):
        a = dict(instruction="A", frames=np.zeros((4, 1, 1, 3)))
        b = dict(instruction="B", frames=np.ones((4, 1, 1, 3)))
        reference = dict(confirmed_step=3, axis_xy=[1., 0.])
        def predict(_, frames, prompt, seed):
            return np.full((len(frames), 7), .0001 if prompt == "A" else 0)
        with patch.object(color, "predict_frames", side_effect=predict):
            item = color.prompt_comparison(None, (a, b), reference, 7, 5.)
        self.assertEqual(item["response"], "below_threshold_on_both_histories")

    def test_expert_can_have_no_resolvable_divergence(self):
        write_demo(self.val, 0, displacement=0.01)
        write_demo(self.val, 5, displacement=0.01)
        rc, report = self.run_cli()
        self.assertEqual(rc, 0)
        self.assertIsNone(report["cases"][0]["expert"]["confirmed_step"])
        self.assertEqual(report["summary"]["layout_status_counts"], {"no_sustained_expert_divergence": 1})

    def test_mismatched_layout_seed_missing_order_and_camera_are_invalid(self):
        write_demo(self.val, 0)
        write_demo(self.val, 5, seed=12)
        write_demo(self.val, 0, index=1)
        write_demo(self.val, 0, index=2)
        write_demo(self.val, 5, index=2, start_rgb=30)
        rc, report = self.run_cli("--layouts", "3")
        self.assertEqual(rc, 1)
        self.assertEqual(report["summary"]["layout_status_counts"], {"invalid": 3})
        self.assertEqual(report["summary"]["compared_layouts"], 0)

    def test_transient_crossing_does_not_establish_a_fork(self):
        a = dict(layout=np.array([[.1, 0], [0, .1], [-.1, 0]]), commands=np.zeros((6, 2)),
                 xy=np.column_stack(([0, .006, 0, .007, .009, .012, .013], np.zeros(7))))
        b = dict(xy=np.zeros((7, 2)), commands=np.zeros((6, 2)))
        result = color.expert_reference(a, b, (0, 2), 5., 3)
        self.assertEqual((result["divergence_step"], result["confirmed_step"]), (3, 5))

    def test_collector_and_offline_checks_share_layout_and_robot_tolerances(self):
        base = dict(seed=1, layout=np.zeros((3, 3)), arm_joints=np.zeros((1, 7)),
                    gripper_closed=np.ones((1, 1)), frames=np.zeros((1, 1, 1, 3)), instruction="Press blue")
        for changed, value, detail in (("layout", 0.001, "different button layout"),
                                       ("arm_joints", 0.006, "robot configuration"),
                                       ("gripper_closed", 0., "robot configuration")):
            record = dict(base, **{changed: np.full_like(base[changed], value)})
            with self.subTest(changed=changed), self.assertRaisesRegex(RuntimeError, detail):
                color.check_pair(base, record, 5)

    def test_existing_report_is_preserved_before_loading_a_model(self):
        self.out.mkdir()
        destination = self.out / "summary.json"
        destination.write_text("previous", encoding="utf-8")
        with patch.object(color, "open_policy") as open_policy, patch("sys.stderr", new=StringIO()):
            with self.assertRaises(SystemExit):
                self.run_cli("--checkpoint", "model.pt")
        open_policy.assert_not_called()
        self.assertEqual(destination.read_text(encoding="utf-8"), "previous")


if __name__ == "__main__":
    unittest.main()
