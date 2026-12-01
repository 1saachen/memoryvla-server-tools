import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


def exporter():
    from rlbench_buttons import instructions

    path = Path(instructions.__file__).with_name("export_rlds.py")
    spec = importlib.util.spec_from_file_location("test_button_exporter", path)
    module = importlib.util.module_from_spec(spec)
    tfds = SimpleNamespace(core=SimpleNamespace(GeneratorBasedBuilder=object, Version=str))
    with patch.dict(sys.modules, tensorflow_datasets=tfds, instructions=instructions):
        spec.loader.exec_module(module)
    return module.CustomFinetuning


def demo(path, order, *, seed=1, first_tick=39, shared=False):
    action = np.zeros((40, 7), dtype=np.float32)
    action[:, 0] = np.arange(40)
    image = np.broadcast_to(np.arange(41, dtype=np.uint8)[:, None, None, None], (41, 1, 1, 3))
    np.savez(path, action=action, image=image, pose=np.zeros((41, 7), np.float32),
             gripper_closed=np.ones((41, 1), np.float32), order=order,
             press_events=list(zip((first_tick, 60, 75), order)), sim_ticks=np.arange(41) * 2,
             instruction="Saved three-button instruction", seed=seed, shared_layout=shared,
             layout=np.eye(3), layout_scale=1.0)


class ButtonExportTest(unittest.TestCase):
    def test_standard_export_accepts_old_npz_without_sim_ticks(self):
        Builder = exporter()
        with tempfile.TemporaryDirectory() as folder:
            train = Path(folder) / "train"
            train.mkdir()
            path = train / "order0_episode00000.npz"
            demo(path, (0, 1, 2))
            with np.load(path, allow_pickle=False) as saved:
                old_fields = {name: saved[name] for name in saved.files if name != "sim_ticks"}
            np.savez(path, **old_fields)
            examples = dict(Builder(source=train.parent, image_size=1)._generate_examples())
        self.assertEqual(list(examples), [path.stem])
        self.assertEqual(len(examples[path.stem]["steps"]), 41)

    def test_mixed_export_ends_single_episodes_at_first_press(self):
        Builder = exporter()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "base/train").mkdir(parents=True)
            (root / "shared/train").mkdir(parents=True)
            demo(root / "base/train/order2_episode00000.npz", (1, 0, 2), seed=8)
            for index in (0, 1):
                for number, order in ((0, (0, 1, 2)), (2, (1, 0, 2)), (5, (2, 1, 0))):
                    demo(root / f"shared/train/order{number}_episode{index:05}.npz", order, shared=True)
            builder = Builder(source=root / "base", image_size=1, single_button_prefixes=True,
                              shared_single_button_source=root / "shared", shared_train_layouts=1)
            examples = dict(builder._generate_examples())
        self.assertEqual(len(examples), 5)
        full = examples["order2_episode00000"]["steps"]
        self.assertEqual(len(full), 41)
        self.assertEqual(full[0]["language_instruction"], "Saved three-button instruction")
        for key, example in examples.items():
            if key == "order2_episode00000":
                continue
            steps = example["steps"]
            self.assertEqual(example["episode_metadata"]["episode_id"], key)
            self.assertEqual(len(steps), 21)
            self.assertEqual(steps[-2]["action"][0], 19)
            self.assertFalse(steps[-2]["is_terminal"])
            self.assertEqual(steps[-1]["observation"]["image"][0, 0, 0], 20)
            np.testing.assert_array_equal(steps[-1]["action"], np.zeros(7))
            self.assertTrue(steps[-1]["is_last"] and steps[-1]["is_terminal"])
        self.assertEqual(examples["single_order2_episode00000"]["steps"][0]["language_instruction"],
                         "Press the green button.")
        self.assertEqual(examples["single_shared_order5_episode00000"]["steps"][0]["language_instruction"],
                         "Press the pink button.")

    def test_rejects_unmatched_shared_layout(self):
        Builder = exporter()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "base/train").mkdir(parents=True)
            (root / "shared/train").mkdir(parents=True)
            demo(root / "base/train/order0_episode00000.npz", (0, 1, 2))
            for number, order in ((0, (0, 1, 2)), (2, (1, 0, 2)), (5, (2, 1, 0))):
                demo(root / f"shared/train/order{number}_episode00000.npz", order,
                     shared=True, seed=number)
            builder = Builder(source=root / "base", image_size=1, single_button_prefixes=True,
                              shared_single_button_source=root / "shared", shared_train_layouts=1)
            with self.assertRaisesRegex(ValueError, "shared layout"):
                list(builder._generate_examples())
