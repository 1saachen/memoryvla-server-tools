"""Export closed-gripper one- and two-button trajectories and record the mixture."""

import argparse
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path
import random
import re

import numpy as np

if __package__:
    from .collect_two_button_pilot import validate_press_sequence
    from .instructions import COLORS, press_and_lift_instruction
else:
    from collect_two_button_pilot import validate_press_sequence
    from instructions import COLORS, press_and_lift_instruction


PAIRS = tuple(permutations(range(3), 2))
SINGLE_FRACTION = 0.225


def select_singles(groups, two_frames):
    rng = random.Random(42)
    colors = []
    for color in range(3):
        examples = sorted(groups[color])
        rng.shuffle(examples)
        colors.append(examples)
    target = two_frames * SINGLE_FRACTION / (1 - SINGLE_FRACTION)
    best_count, best_gap, total = 0, float("inf"), 0
    for index, triplet in enumerate(zip(*colors), start=1):
        total += sum(frames for _, frames in triplet)
        gap = abs(total - target)
        if gap < best_gap:
            best_count, best_gap = index, gap
    if not best_count:
        raise ValueError("Single-button source must contain all three colors")
    return [entry for entries in colors for entry in entries[:best_count]]


def inventory(single_dir, two_dir, expected_layouts, *, press_and_lift=False):
    singles = defaultdict(list)
    if not press_and_lift:
        for path in sorted(single_dir.glob("*.npz")):
            with np.load(path, allow_pickle=False) as demo:
                order = tuple(demo["order"])
                if len(order) != 1 or order[0] not in range(3):
                    raise ValueError(f"{path}: invalid single-button order {order}")
                singles[order[0]].append((path, len(demo["action"])))

    groups = defaultdict(dict)
    for path in sorted(two_dir.glob("*/*.npz")):
        match = re.fullmatch(r"pair([0-5])_episode(\d{5})\.npz", path.name)
        if match is None:
            raise ValueError(f"Unexpected two-button file: {path}")
        pair, index = map(int, match.groups())
        if index not in range(expected_layouts) or pair in groups[index]:
            raise ValueError(f"Unexpected or duplicate episode {path}")
        groups[index][pair] = path

    twos, lift_prefixes = [], []
    seeds = set()
    used_layouts = []
    for index, group in sorted(groups.items()):
        if sorted(group) != list(range(6)):
            print(f"Skipping incomplete layout {index}: {len(group)}/6 orders", flush=True)
            continue
        with np.load(single_dir / f"new_order0_episode{index:05d}.npz", allow_pickle=False) as original:
            seed_ref, layout_ref = int(original["seed"]), original["layout"]
        if seed_ref in seeds:
            raise ValueError(f"Layout {index}: repeated layout seed {seed_ref}")
        seeds.add(seed_ref)
        for pair, path in sorted(group.items()):
            with np.load(path, allow_pickle=False) as demo:
                seed, layout = int(demo["seed"]), demo["layout"]
                if tuple(demo["order"]) != PAIRS[pair]:
                    raise ValueError(f"{path}: incorrect saved order")
                if seed != seed_ref or not np.allclose(layout, layout_ref, atol=1e-4, rtol=0):
                    raise ValueError(f"{path}: scene differs from the original single-button layout")
                size = len(demo["action"])
                twos.append((path, size))
                # The two orders with this first color each provide a prefix. Alternate by layout.
                if press_and_lift and pair % 2 == index % 2:
                    lift_prefixes.append((path, size, int(demo["home_indices"][1])))
        used_layouts.append(index)
    if not twos:
        raise ValueError("No complete two-button layouts")
    selected = lift_prefixes if press_and_lift else select_singles(singles, sum(n for _, n in twos))
    return selected, twos, sorted(set(range(expected_layouts)) - set(used_layouts))


def encode_episode(builder, path, kind, expected_actions, *, press_and_lift=False, lift_prefix=False):
    with np.load(path, allow_pickle=False) as d:
        action, image, pose, closed, opening = (
            d[k] for k in ("action", "image", "pose", "gripper_closed", "gripper_open_fraction")
        )
        order = tuple(d["order"])
        events, ticks = d["press_events"], d["sim_ticks"]
        instruction = str(d["instruction"].item())
        size = expected_actions
        if (size < 16 or action.shape != (size, 7) or image.shape != (size + 1, 224, 224, 3)
                or image.dtype != np.uint8 or pose.shape != (size + 1, 7)
                or not np.isfinite(action).all() or not np.isfinite(pose).all()
                or closed.shape != (size + 1, 1) or not np.all(closed == 1)
                or opening.shape != (size + 1,) or not np.isfinite(opening).all()
                or np.any(opening > 0.1) or np.any(action[:, 6] != 0)):
            raise ValueError(f"{path}: invalid closed-gripper frames or actions")
        if (events.shape != (kind, 2) or tuple(events[:, 1]) != order
                or ticks.shape != (size + 1,) or np.any(np.diff(ticks) <= 0)
                or not ticks[0] < events[0, 0] or not ticks[-2] < events[-1, 0] <= ticks[-1]
                or not d["terminal_displacement_mm"][order[-1]] >= 3.0):
            raise ValueError(f"{path}: incorrect press events or terminal action")
        names = [f"the {COLORS[color]} button" for color in order]
        if instruction != "Press " + ", then ".join(names) + ".":
            raise ValueError(f"{path}: instruction does not match recorded press sequence")
        if kind == 2:
            press_home = int(d["home_indices"][1])
            if not 0 < press_home < size:
                raise ValueError(f"{path}: invalid return-home frame")
            first, home, second = validate_press_sequence(order, events.tolist(), {1: ticks[press_home]}, ticks)
            if not np.array_equal(d["press_indices"], [first, second]) or home != press_home:
                raise ValueError(f"{path}: mismatched press or return-home index")
        if lift_prefix:
            if kind != 2 or not press_and_lift or press_home < 16:
                raise ValueError(f"{path}: invalid source for a press-and-lift prefix")
            kind, order = 1, order[:1]
            action = action[:press_home]
            image, pose, closed = (frames[:press_home + 1] for frames in (image, pose, closed))
        if press_and_lift:
            instruction = press_and_lift_instruction(order)
        key = f"buttons{kind}_{path.stem}"
        return key, builder._encode(key, image, pose, closed, action, instruction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("single_dir", type=Path)
    parser.add_argument("two_dir", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--layouts", type=int, required=True)
    parser.add_argument("--press-and-lift", action="store_true",
                        help="Use one press-and-return prefix per first color and layout, with explicit lift prompts")
    args = parser.parse_args()
    singles, twos, skipped = inventory(args.single_dir, args.two_dir, args.layouts,
                                       press_and_lift=args.press_and_lift)
    if args.press_and_lift and skipped:
        raise ValueError(f"Missing complete double-button demonstrations for layouts: {skipped}")
    count = len(singles) + len(twos)
    single_frames = sum(row[-1] for row in singles)
    two_frames = sum(n for _, n in twos)
    report = dict(single_episodes=len(singles), two_episodes=len(twos), used_layouts=len(twos) // 6,
                  skipped_layout_indices=skipped, single_action_frames=single_frames, two_action_frames=two_frames,
                  single_action_fraction=single_frames / (single_frames + two_frames))
    if args.press_and_lift:
        report["press_and_lift"] = True
    print("EXPORTING", json.dumps(report), flush=True)

    import tensorflow_datasets as tfds
    from export_rlds import CustomFinetuning

    def generate():
        if args.press_and_lift:
            for path, n, _ in singles:
                yield encode_episode(builder, path, 2, n, press_and_lift=True, lift_prefix=True)
        else:
            for path, n in singles:
                yield encode_episode(builder, path, 1, n)
        for path, n in twos:
            yield encode_episode(builder, path, 2, n, press_and_lift=args.press_and_lift)

    builder = CustomFinetuning(source=args.single_dir, image_size=224, data_dir=str(args.data_root),
                               episode_generator=generate)
    if Path(builder.data_dir).exists():
        raise FileExistsError(builder.data_dir)
    builder.download_and_prepare()
    reader = tfds.builder_from_directory(builder.data_dir)
    if reader.info.splits["train"].num_examples != count:
        raise RuntimeError("Exported episode count does not match the audited manifest")
    example = next(iter(reader.as_dataset(split="train").take(1)))
    step = next(iter(example["steps"].as_numpy_iterator()))
    if not step["is_first"] or step["observation"]["gripper_closed"][0] != 1 or step["action"][6] != 0:
        raise RuntimeError("RLDS round trip did not preserve the closed initial observation")
    (args.data_root / "mixture.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"RLDS READY {builder.data_dir}: {count} episodes", flush=True)


if __name__ == "__main__":
    main()
