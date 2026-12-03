"""Export replay-validated button episodes to MemoryVLA's custom_finetuning dataset."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds
from instructions import COLORS, paper_instruction


SINGLE_BUTTON_ORDERS = {0: (0, 1, 2), 2: (1, 0, 2), 5: (2, 1, 0)}


class CustomFinetuning(tfds.core.GeneratorBasedBuilder):
    VERSION = tfds.core.Version("1.0.0")

    def __init__(self, *, source, image_size, instruction_style="saved",
                 single_button_prefixes=False, shared_single_button_source=None,
                 shared_train_layouts=16, episode_generator=None, include_return_indices=False, **kwargs):
        self.source = source
        self.image_size = image_size
        self.instruction_style = instruction_style
        self.single_button_prefixes = single_button_prefixes
        self.shared_single_button_source = shared_single_button_source
        self.shared_train_layouts = shared_train_layouts
        self.episode_generator = episode_generator
        self.include_return_indices = include_return_indices
        if shared_train_layouts < 1:
            raise ValueError("shared_train_layouts must be positive")
        super().__init__(**kwargs)

    def _info(self):
        tensor = tfds.features.Tensor
        metadata = {"episode_id": tfds.features.Text()}
        if self.include_return_indices:
            metadata["return_indices"] = tensor(shape=(None,), dtype=np.int32)
        return tfds.core.DatasetInfo(builder=self, features=tfds.features.FeaturesDict({
            "steps": tfds.features.Dataset({
                "observation": {
                    "image": tfds.features.Image(
                        shape=(self.image_size, self.image_size, 3), encoding_format="png"
                    ),
                    "base_pose_tool_reached": tensor(shape=(7,), dtype=np.float32),
                    "gripper_closed": tensor(shape=(1,), dtype=np.float32),
                },
                "action": tensor(shape=(7,), dtype=np.float32),
                "language_instruction": tfds.features.Text(),
                "is_first": tfds.features.Scalar(dtype=np.bool_),
                "is_last": tfds.features.Scalar(dtype=np.bool_),
                "is_terminal": tfds.features.Scalar(dtype=np.bool_),
            }),
            "episode_metadata": metadata,
        }))

    def _split_generators(self, dl_manager):
        # MemoryVLA computes normalization over "all"; export only train here.
        return {"train": self._generate_examples()}

    def _generate_examples(self):
        if self.episode_generator is not None:
            yield from self.episode_generator()
            return
        paths = sorted((self.source / "train").glob("order*_episode*.npz"))
        if not paths:
            raise ValueError(f"No training episodes in {self.source / 'train'}")
        shared_paths = []
        if self.shared_single_button_source is not None:
            shared_paths = self._shared_paths()
        for path, shared in itertools.chain(((path, False) for path in paths),
                                            ((path, True) for path in shared_paths)):
            add_single = shared or self.single_button_prefixes
            with np.load(path, allow_pickle=False) as episode:
                action = episode["action"]
                image = episode["image"]
                pose = episode["pose"]
                closed = episode["gripper_closed"]
                order = episode["order"]
                events = episode["press_events"]
                instruction = str(episode["instruction"].item())
                ticks = episode["sim_ticks"] if add_single else None
            if len(action) < 16 or action.shape != (len(image) - 1, 7):
                raise ValueError(f"{path}: expected >=16 actions and one more observation than actions")
            if sorted(order.tolist()) != [0, 1, 2] or events.shape != (3, 2):
                raise ValueError(f"{path}: expected three distinct target buttons and three presses")
            if not np.array_equal(events[:, 1], order) or np.any(np.diff(events[:, 0]) <= 0):
                raise ValueError(f"{path}: the recorded press sequence is invalid")
            if pose.shape != (len(image), 7) or closed.shape != (len(image), 1):
                raise ValueError(f"{path}: invalid proprioception shape")
            if not all(np.isfinite(x).all() for x in (pose, action, closed)) or not instruction:
                raise ValueError(f"{path}: missing instruction or non-finite numeric fields")
            if image.shape[1:] != (self.image_size, self.image_size, 3) or image.dtype != np.uint8:
                raise ValueError(f"{path}: unexpected RGB shape or dtype")
            if not shared:
                full_instruction = paper_instruction(order) if self.instruction_style == "paper" else instruction
                yield path.stem, self._encode(path.stem, image, pose, closed, action, full_instruction)
            if add_single:
                if (ticks.shape != (len(image),) or not np.all(np.isfinite(ticks))
                        or np.any(ticks[1:] < ticks[:-1]) or not ticks[0] < events[0, 0] <= ticks[-1]):
                    raise ValueError(f"{path}: first press does not align with the recorded frames")
                stop = int(np.searchsorted(ticks, events[0, 0]))
                key = f"single_shared_{path.stem}" if shared else f"single_{path.stem}"
                yield key, self._encode(key, image, pose, closed, action[:stop],
                                        f"Press the {COLORS[order[0]]} button.")

    def _shared_paths(self):
        paths = []
        train = self.shared_single_button_source / "train"
        for index in range(self.shared_train_layouts):
            layout_ref = None
            for order_id, expected in SINGLE_BUTTON_ORDERS.items():
                path = train / f"order{order_id}_episode{index:05}.npz"
                with np.load(path, allow_pickle=False) as episode:
                    seed = int(episode["seed"].item())
                    layout = episode["layout"]
                    if not bool(episode["shared_layout"].item()) or tuple(episode["order"]) != expected:
                        raise ValueError(f"{path}: invalid shared layout or target order")
                if layout_ref is None:
                    layout_ref = layout
                    seed_ref = seed
                elif seed != seed_ref or not np.allclose(layout, layout_ref, rtol=0, atol=1e-4):
                    raise ValueError(f"{path}: shared layout differs between target colors")
                paths.append(path)
        return paths

    @staticmethod
    def _encode(key, image, pose, closed, action, instruction):
        terminal_action = np.zeros(7, dtype=np.float32)
        terminal_action[6] = action[-1, 6]
        all_actions = np.vstack([action, terminal_action])
        steps = []
        for i, control in enumerate(all_actions):
            last = i == len(all_actions) - 1
            steps.append({
                "observation": {
                    "image": image[i],
                    "base_pose_tool_reached": pose[i],
                    "gripper_closed": closed[i],
                },
                "action": control,
                "language_instruction": instruction,
                "is_first": i == 0,
                "is_last": last,
                "is_terminal": last,
            })
        return {"steps": steps, "episode_metadata": {"episode_id": key}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--instruction-style", choices=("saved", "paper"), default="saved")
    parser.add_argument("--single-button-prefixes", action="store_true",
                        help="Add each training demonstration through its first press with a single-button instruction")
    parser.add_argument("--shared-single-button-source", type=Path,
                        help="Add blue, green and pink first-press prefixes on shared training layouts")
    parser.add_argument("--shared-train-layouts", type=int, default=16,
                        help="Use this many consecutive shared layout indices starting at zero")
    args = parser.parse_args()
    builder = CustomFinetuning(
        source=args.source, data_dir=str(args.data_root), image_size=args.image_size,
        instruction_style=args.instruction_style,
        single_button_prefixes=args.single_button_prefixes,
        shared_single_button_source=args.shared_single_button_source,
        shared_train_layouts=args.shared_train_layouts,
    )
    if Path(builder.data_dir).exists():
        raise FileExistsError(f"{builder.data_dir} exists. Choose a fresh --data-root.")
    builder.download_and_prepare()
    reader = tfds.builder_from_directory(builder.data_dir)
    example = next(iter(reader.as_dataset(split="train").take(1)))
    steps = list(itertools.islice(example["steps"].as_numpy_iterator(), 2))
    if len(steps) != 2 or not steps[0]["is_first"] or steps[0]["action"].shape != (7,):
        raise RuntimeError("TFDS round-trip did not preserve the expected step schema.")
    print(f"{builder.data_dir}: {reader.info.splits['train'].num_examples} training episodes")


if __name__ == "__main__":
    main()
