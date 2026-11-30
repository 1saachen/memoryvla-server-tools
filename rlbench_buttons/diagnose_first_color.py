"""Measure expert first-target divergence and prompt response on matched validation layouts."""

import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import zipfile

import numpy as np

from diagnostic_runtime import add_policy_arguments, open_policy
from eval_buttons import COLORS, ORDERS
from instructions import paper_instruction
from layout import check_shared_start
from probe_actions import predict_frames


def load_demo(path, order_id):
    expected = ORDERS[order_id]
    with np.load(path, allow_pickle=False) as data:
        if tuple(data["order"]) != expected:
            raise ValueError(f"{path.name}: saved order differs from filename")
        names = [COLORS[i] for i in expected]
        saved = "Press the {} button, then the {} button, then the {} button.".format(*names)
        instruction = str(data["instruction"].item())
        if instruction not in (saved, paper_instruction(expected)):
            raise ValueError(f"{path.name}: instruction does not match expected order")
        ticks, events = data["sim_ticks"], data["press_events"]
        actions, poses = data["action"], data["pose"]
        if (actions.ndim != 2 or actions.shape[1] != 7 or poses.shape != (len(actions) + 1, 7)
                or ticks.shape != (len(poses),) or not np.all(np.diff(ticks) >= 0)
                or events.shape != (3, 2) or tuple(events[:, 1]) != expected
                or not np.all(np.diff(events[:, 0]) > 0)):
            raise ValueError(f"{path.name}: invalid actions, poses or press events")
        stop = int(np.searchsorted(ticks, events[0, 0]))
        if not 0 < stop < len(ticks):
            raise ValueError(f"{path.name}: first press lies outside recorded actions")
        images = data["image"]
        if (images.ndim != 4 or images.shape[-1] != 3 or len(images) != len(poses)
                or images.dtype != np.uint8):
            raise ValueError(f"{path.name}: expected one uint8 RGB frame per pose")
        layout, joints, gripper = data["layout"], data["arm_joints"][:1], data["gripper_closed"][:1]
        if (layout.shape != (3, 3) or joints.shape != (1, 7) or gripper.shape != (1, 1)
                or not all(np.isfinite(x).all() for x in (layout, poses, actions, joints, gripper))):
            raise ValueError(f"{path.name}: invalid layout, robot state or actions")
        return dict(seed=int(data["seed"].item()), layout=layout, arm_joints=joints, gripper_closed=gripper,
                    instruction=instruction, frames=images[:stop].copy(),
                    xy=poses[:stop + 1, :2].astype(float), commands=actions[:stop, :2].astype(float))


def check_pair(a, b, second_order):
    if a["seed"] != b["seed"]:
        raise ValueError("the demonstrations have different layout seeds")
    check_shared_start(b, a, second_order)
    if a["frames"].shape[1:] != b["frames"].shape[1:]:
        raise ValueError("the two demonstrations have different camera frame shapes")
    if a["instruction"].split()[0] != b["instruction"].split()[0]:
        raise ValueError("the demonstrations use different instruction templates")
    return float(np.abs(a["frames"][0].astype(float) - b["frames"][0]).mean())


def expert_reference(a, b, first_colors, threshold_mm, sustain):
    separation = a["layout"][first_colors[0], :2] - a["layout"][first_colors[1], :2]
    distance = np.linalg.norm(separation)
    if distance < 1e-6:
        raise ValueError("target buttons have no distinguishable XY separation")
    axis = separation / distance
    limit = min(len(a["commands"]), len(b["commands"]))
    # Index zero corresponds to one executed action. Remove each tip's reset offset.
    delta_a = a["xy"][1:limit + 1] - a["xy"][0]
    delta_b = b["xy"][1:limit + 1] - b["xy"][0]
    projected_mm = 1000 * (delta_a - delta_b) @ axis
    reference = dict(axis_xy=axis.tolist(), target_separation_mm=float(distance * 1000),
                     common_approach_actions=limit, projection_by_step_mm=projected_mm.tolist(),
                     divergence_step=None, confirmed_step=None,
                     confirmed_displacement_projection_mm=None, confirmed_command_projection_mm=None)
    run = 0
    for step, value in enumerate(projected_mm, start=1):
        run = run + 1 if value >= threshold_mm else 0
        if run == sustain:
            commands = (a["commands"][:step] - b["commands"][:step]).sum(axis=0)
            reference.update(divergence_step=step - sustain + 1, confirmed_step=step,
                             confirmed_displacement_projection_mm=float(value),
                             confirmed_command_projection_mm=float(1000 * commands @ axis))
            break
    return reference


def prompt_comparison(policy, demos, reference, seed, threshold_mm):
    end = reference["confirmed_step"]
    axis = np.asarray(reference["axis_xy"])
    prompts = [demo["instruction"] for demo in demos]
    contrasts = []
    for demo in demos:
        # Replay the exact same RGB frames for both prompts, reseeding and clearing
        # memory at frame zero of each replay. Keep each source history separate.
        frames = demo["frames"][:end]
        sums = [predict_frames(policy, frames, prompt, seed)[:, :2].sum(axis=0) * 1000
                for prompt in prompts]
        contrasts.append(dict(xy_command_sums_mm=[xy.tolist() for xy in sums],
                              projection_mm=float((sums[0] - sums[1]) @ axis)))
    projected = [c["projection_mm"] for c in contrasts]
    if min(projected) >= threshold_mm:
        response = "toward_on_both_histories"
    elif max(projected) <= -threshold_mm:
        response = "away_on_both_histories"
    elif max(abs(x) for x in projected) < threshold_mm:
        response = "below_threshold_on_both_histories"
    else:
        response = "mixed_across_histories"
    return dict(policy_seed=seed, reference_histories=contrasts, response=response)


def evaluate_pair(split, index, args, policy):
    paths = [split / f"order{order}_episode{index:05}.npz" for order in args.orders]
    row = dict(episode_index=index, orders=list(args.orders), episode_ids=[path.stem for path in paths])
    try:
        a, b = [load_demo(path, order) for path, order in zip(paths, args.orders)]
        row["initial_rgb_mae_255"] = check_pair(a, b, args.orders[1])
        if row["initial_rgb_mae_255"] > args.max_start_rgb_mae:
            raise ValueError("initial RGB difference exceeds configured tolerance")
        row["layout_seed"] = a["seed"]
        row["prompts"] = [a["instruction"], b["instruction"]]
        colors = [ORDERS[o][0] for o in args.orders]
        row["expert"] = expert_reference(a, b, colors, args.threshold_mm, args.sustain)
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, zipfile.BadZipFile) as exc:
        return dict(row, status="invalid", reason=str(exc))
    if row["expert"]["confirmed_step"] is None:
        return dict(row, status="no_sustained_expert_divergence")
    if policy is None:
        return dict(row, status="expert_only")
    row["policy"] = [prompt_comparison(policy, (a, b), row["expert"], seed, args.threshold_mm)
                     for seed in args.policy_seeds]
    return dict(row, status="compared")


def summarize(cases):
    counts = Counter(row["status"] for row in cases)
    compared = [c for c in cases if c["status"] == "compared"]
    responses = Counter(item["response"] for c in compared for item in c["policy"])
    toward = "toward_on_both_histories"
    return dict(requested_layouts=len(cases), layout_status_counts=dict(counts),
                compared_layouts=len(compared), layout_seed_response_counts=dict(responses),
                compared_layouts_toward_on_both_histories_for_every_seed=sum(
                    all(item["response"] == toward for item in c["policy"]) for c in compared))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Root of the shared-layout NPZ splits")
    parser.add_argument("output", type=Path, help="Write summary.json here")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--layouts", type=int, default=6, help="Consecutive layout indices starting at 0")
    parser.add_argument("--orders", type=int, nargs=2, default=(0, 5), choices=range(6),
                        help="Two orders with different first colors; default blue/green/pink vs pink/green/blue")
    parser.add_argument("--policy-seeds", type=int, nargs="+", default=[7, 47, 107])
    parser.add_argument("--threshold-mm", type=float, default=5., help="Minimum absolute projected contrast")
    parser.add_argument("--sustain", type=int, default=3, help="Consecutive qualifying expert steps")
    parser.add_argument("--max-start-rgb-mae", type=float, default=1., help="Maximum initial RGB MAE, 0-255")
    add_policy_arguments(parser, checkpoint_required=False)
    args = parser.parse_args(argv)
    if (args.layouts < 1 or args.sustain < 1 or not np.isfinite(args.threshold_mm)
            or args.threshold_mm <= 0 or not 0 <= args.max_start_rgb_mae <= 255):
        parser.error("invalid layout count, confirmation duration, projection threshold or RGB tolerance")
    if ORDERS[args.orders[0]][0] == ORDERS[args.orders[1]][0]:
        parser.error("orders must request different first colors")
    if any(s < 0 for s in args.policy_seeds) or len(set(args.policy_seeds)) != len(args.policy_seeds):
        parser.error("policy seeds must be non-negative and unique")
    split = args.data / args.split
    if not split.is_dir():
        parser.error(f"split directory does not exist: {split}")
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "summary.json"
    if destination.exists():
        parser.error(f"report already exists: {destination}. Choose a new output directory.")
    context = open_policy(args, chunk_steps=1) if args.checkpoint else nullcontext((None, None))
    with context as (policy, info):
        cases = [evaluate_pair(split, i, args, policy) for i in range(args.layouts)]
    summary = summarize(cases)
    report = dict(data=str(split.resolve()), split=args.split,
                  checkpoint=str(args.checkpoint.resolve()) if args.checkpoint else None,
                  policy_info=info, orders=args.orders, policy_seeds=args.policy_seeds,
                  threshold_mm=args.threshold_mm, sustain=args.sustain, max_start_rgb_mae=args.max_start_rgb_mae,
                  axis_definition="First order's target XY minus second order's target XY, normalized.",
                  step_definition="Count of executed expert actions since reset. Frame 0 precedes action 1.",
                  history_definition="One row per source episode in episode_ids order. Both prompts use identical "
                                     "frames, policy seed and reset within each source. Predictions are commands.",
                  summary=summary, cases=cases)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print(json.dumps(summary), flush=True)
    return 1 if summary["layout_status_counts"].get("invalid", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
