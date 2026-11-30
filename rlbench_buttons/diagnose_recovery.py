"""Measure first-button approach and recovery after matched expert handoffs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .eval_buttons import COLORS, HANDOFF_LEAD, ORDERS, expert_prefix_steps, request_actions
else:
    from eval_buttons import COLORS, HANDOFF_LEAD, ORDERS, expert_prefix_steps, request_actions


ARMS = ("start", "middle", "middle_left", "middle_right", "late")


def load_case(path, order):
    with np.load(path, allow_pickle=False) as data:
        if tuple(data["order"]) != ORDERS[order]:
            raise ValueError(f"{path}: filename and saved order disagree")
        poses, actions, ticks = data["pose"], data["action"], data["sim_ticks"]
        presses = data["press_events"]
        if (poses.shape != (len(actions) + 1, 7) or actions.shape != (len(poses) - 1, 7)
                or ticks.shape != (len(poses),) or np.any(np.diff(ticks) <= 0)
                or presses.shape != (3, 2) or tuple(presses[:, 1]) != ORDERS[order]):
            raise ValueError(f"{path}: inconsistent expert trajectory or press events")
        press_frame = int(np.searchsorted(ticks, presses[0, 0]))
        if not 0 < press_frame < len(poses):
            raise ValueError(f"{path}: first press outside saved trajectory")
        return dict(poses=poses[:press_frame + 1], grippers=actions[:press_frame, 6],
                    saved_reset_rgb=data["image"][0].copy(),
                    ticks=ticks, press_tick=int(presses[0, 0]), press_frame=press_frame,
                    seed=int(data["seed"]), layout=data["layout"],
                    layout_scale=float(data.get("layout_scale", 1.0)),
                    instruction=str(data["instruction"].item()), order=order)


def conditions(case, offset_mm):
    press_frame = case["press_frame"]
    middle = press_frame // 2
    late = (expert_prefix_steps(case["ticks"], case["press_tick"])
            if press_frame >= HANDOFF_LEAD else None)
    # A coincident handoff adds no independent stage; keep that case visible.
    if middle <= 0 or middle == late:
        middle = None
    return [("start", 0, 0.0), ("middle", middle, 0.0),
            ("middle_left", middle, offset_mm), ("middle_right", middle, -offset_mm),
            ("late", late if late and late > 0 else None, 0.0)]


def lateral_axis(case):
    """Left of the initial tool-to-first-button direction, in the world XY plane."""
    target = case["layout"][ORDERS[case["order"]][0], :2]
    direction = target - case["poses"][0, :2]
    length = np.linalg.norm(direction)
    if length < 1e-6:
        raise ValueError("No horizontal start-to-target direction for a signed lateral offset")
    return np.array([-direction[1], direction[0]]) / length


def first_event(events, target):
    if not events:
        return None, False
    tick = events[0][0]
    buttons = [COLORS[index] for time, index in events if time == tick]
    return buttons, buttons == [COLORS[target]]


def rotation_difference_deg(first, second):
    first, second = np.asarray(first), np.asarray(second)
    cosine = abs(np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second)))
    return float(np.degrees(2 * np.arccos(np.clip(cosine, 0, 1))))


def run_arm(case, arm, prefix, offset_mm, axis, seed, horizon, measure_steps,
            *, reset, predict, expert_command, step, task, simulation_errors,
            neutral_prefix=None):
    """Only the current RGB and saved instruction enter predict()."""
    row = dict(arm=arm, prefix_steps=prefix, requested_offset_mm=offset_mm,
               policy_steps_attempted=0, policy_steps_executed=0, policy_started=False,
               first_touch=None, first_correct=False, error=None, measurements={})
    if prefix is None:
        return dict(row, end_reason="stage_unavailable")
    target = ORDERS[case["order"]][0]
    button_xy = case["layout"][target, :2]
    phase = "reset"
    preceding = hashlib.sha256()
    pixel_maes, position_errors, rotation_errors = [], [], []
    try:
        obs = reset()
        row["reset_rgb_mad_vs_saved"] = float(np.abs(
            np.asarray(obs.front_rgb, dtype=np.int16) - case["saved_reset_rgb"]).mean())
        phase = "expert_prefix"
        for i in range(prefix):
            # All three middle arms receive the same number of pre-intervention
            # observations and draw the same number of diffusion samples.
            preceding.update(np.ascontiguousarray(obs.front_rgb).tobytes())
            preceding.update(np.ascontiguousarray(obs.gripper_pose).tobytes())
            if neutral_prefix is not None and arm == "middle":
                neutral_prefix.append((obs.front_rgb.copy(), obs.gripper_pose.copy()))
            elif neutral_prefix is not None and i < len(neutral_prefix):
                image, pose = neutral_prefix[i]
                pixel_maes.append(float(np.abs(obs.front_rgb.astype(np.int16) - image).mean()))
                position_errors.append(float(1000 * np.linalg.norm(obs.gripper_pose[:3] - pose[:3])))
                rotation_errors.append(rotation_difference_deg(obs.gripper_pose[3:], pose[3:]))
            predict(obs, i == 0, seed)
            next_pose = case["poses"][i + 1].astype(float, copy=True)
            if i + 1 == prefix:
                next_pose[:2] += offset_mm * axis / 1000
            action = expert_command(obs.gripper_pose, next_pose, case["grippers"][i])
            obs, _, done = step(action)
            if done or task.events:
                return dict(row, end_reason="expert_prefix_terminated",
                            prefix_completed_steps=i + 1, setup_press_events=list(task.events))
        start_pose = np.asarray(obs.gripper_pose[:3], dtype=float).copy()
        reference = case["poses"][prefix, :3]
        start_error = 1000 * (start_pose - reference)
        requested_error = start_error - np.r_[offset_mm * axis, 0.0]
        start_range = float(np.linalg.norm(button_xy - start_pose[:2]) * 1000)
        row.update(policy_started=True, pre_intervention_sha256=preceding.hexdigest(),
                   handoff_pose_xyz_mm=(start_pose * 1000).tolist(),
                   handoff_quat_xyzw=np.asarray(obs.gripper_pose[3:]).tolist(),
                   handoff_tracking_error_xyz_mm=start_error.tolist(),
                   handoff_error_from_requested_mm=float(np.linalg.norm(requested_error)),
                   handoff_error_from_requested_deg=rotation_difference_deg(
                       obs.gripper_pose[3:], case["poses"][prefix, 3:]),
                   actual_offset_from_saved_mm=float(np.dot(start_error[:2], axis)),
                   initial_target_xy_distance_mm=start_range, min_target_xy_distance_mm=start_range)
        if pixel_maes:
            row["prefix_vs_control"] = dict(frames=len(pixel_maes), max_rgb_mae=max(pixel_maes),
                                            mean_rgb_mae=float(np.mean(pixel_maes)),
                                            max_xyz_mm=max(position_errors), max_rotation_deg=max(rotation_errors))
        if arm == "start":
            row["policy_xyz_mm"] = [(1000 * start_pose).tolist()]
        phase = "policy"
        command_sum = np.zeros(2)
        for index in range(1, horizon + 1):
            action = np.array(predict(obs, prefix == 0 and index == 1, seed), dtype=float, copy=True)
            row["policy_steps_attempted"] = index
            action[6] = 0.0  # Match the center50 evaluation's fixed closed gripper.
            obs, _, done = step(action)
            row["policy_steps_executed"] = index
            if arm == "start":
                row["policy_xyz_mm"].append((1000 * np.asarray(obs.gripper_pose[:3])).tolist())
            command_sum += action[:2] * 1000
            xy = np.asarray(obs.gripper_pose[:2], dtype=float)
            distance = float(np.linalg.norm(button_xy - xy) * 1000)
            row["min_target_xy_distance_mm"] = min(row["min_target_xy_distance_mm"], distance)
            if index in (1, measure_steps):
                row["measurements"][str(index)] = dict(
                    executed_xy_mm=(1000 * (xy - start_pose[:2])).tolist(),
                    commanded_xy_mm=command_sum.tolist(),
                    target_distance_reduction_mm=start_range - distance)
            if task.events:
                row["first_touch"], row["first_correct"] = first_event(task.events, target)
                row["first_touch_after_policy_steps"] = index
                return dict(row, end_reason="first_touch")
            if done:
                return dict(row, end_reason="environment_terminated")
        return dict(row, end_reason="horizon")
    except simulation_errors as exc:
        if phase == "policy" and task.events:
            row["first_touch"], row["first_correct"] = first_event(task.events, target)
            row["first_touch_after_policy_steps"] = row["policy_steps_attempted"]
        return dict(row, end_reason=f"{phase}_error", error=str(exc), error_type=type(exc).__name__)


def paired_recovery(neutral, shifted, axis, offset_mm, measure_steps):
    """Positive corrected displacement means closing the lateral gap to the control trajectory."""
    result = dict(arm=shifted["arm"], eligible=False, comparisons={})
    if not neutral["policy_started"] or not shifted["policy_started"]:
        return dict(result, reason="handoff_unavailable")
    neutral_pose = np.array(neutral["handoff_pose_xyz_mm"])
    change = np.array(shifted["handoff_pose_xyz_mm"]) - neutral_pose
    dose = float(change[:2] @ axis)
    off_axis = float(np.linalg.norm(change - np.r_[dose * axis, 0.0]))
    rotation = rotation_difference_deg(neutral["handoff_quat_xyzw"], shifted["handoff_quat_xyzw"])
    # Fixed before inspecting results: require correct sign and a physically
    # delivered offset within max(2 mm, 25%) of the requested perturbation.
    tolerance = max(2.0, 0.25 * abs(offset_mm))
    dose_ok = (dose * offset_mm > 0 and abs(dose - offset_mm) <= tolerance
               and off_axis <= tolerance and rotation <= 1.0)
    matched = neutral["pre_intervention_sha256"] == shifted["pre_intervention_sha256"]
    diffs = shifted.get("prefix_vs_control", {})
    within_tolerance = matched or (diffs.get("frames") == shifted["prefix_steps"]
                                    and diffs["max_rgb_mae"] <= 1.0
                                    and diffs["max_xyz_mm"] <= 2.0
                                    and diffs["max_rotation_deg"] <= 1.0)
    result.update(actual_paired_offset_mm=dose, off_axis_shift_mm=off_axis, handoff_rotation_deg=rotation,
                  dose_tolerance_mm=tolerance, dose_verified=bool(dose_ok),
                  prefix_exact_match=matched, prefix_within_tolerance=within_tolerance,
                  prefix_comparison=diffs, eligible=bool(dose_ok and within_tolerance))
    for k in sorted({1, measure_steps}):
        a = neutral["measurements"].get(str(k))
        b = shifted["measurements"].get(str(k))
        if a is None or b is None:
            result["comparisons"][str(k)] = {"available": False}
            continue
        values = dict(available=True, target_distance_reduction_mm=b["target_distance_reduction_mm"],
                      target_progress_vs_control_mm=b["target_distance_reduction_mm"] - a["target_distance_reduction_mm"])
        for key in ("commanded", "executed"):
            extra = np.subtract(b[f"{key}_xy_mm"], a[f"{key}_xy_mm"])
            values[f"{key}_correction_vs_control_mm"] = float(-np.sign(offset_mm) * (extra @ axis))
        remaining_gap = dose - np.sign(offset_mm) * values["executed_correction_vs_control_mm"]
        values["remaining_lateral_gap_mm"] = float(remaining_gap)
        values["lateral_gap_reduction_mm"] = float(abs(dose) - abs(remaining_gap))
        result["comparisons"][str(k)] = values
    return result


def summarize(episodes, pairs, measure_steps):
    by_arm = {}
    for arm in ARMS:
        rows = [row for row in episodes if row["arm"] == arm]
        started = [row for row in rows if row["policy_started"]]
        by_arm[arm] = dict(planned=len(rows), policy_started=len(started),
                           first_correct=sum(row["first_correct"] for row in started),
                           any_first_touch=sum(row["first_touch"] is not None for row in started),
                           policy_errors_before_first_touch=sum(row["end_reason"] == "policy_error" and
                                                                row["first_touch"] is None for row in started),
                           jacobian_ik_before_first_touch=sum(
                               row["end_reason"] == "policy_error" and row["first_touch"] is None
                               and "ik via jacobian" in (row["error"] or "").lower() for row in started),
                           end_reasons=dict(Counter(row["end_reason"] for row in rows)))
    by_side = {}
    for arm in ("middle_left", "middle_right"):
        selected = [p for p in pairs if p["arm"] == arm]
        eligible = [p for p in selected if p["eligible"]]
        times = {}
        for k in sorted({1, measure_steps}):
            records = [p["comparisons"][str(k)] for p in eligible
                       if p["comparisons"][str(k)]["available"]]
            corrections = [r["executed_correction_vs_control_mm"] for r in records]
            times[str(k)] = dict(measured_pairs=len(records),
                                 closer_to_control_trajectory=sum(r["lateral_gap_reduction_mm"] > 0 for r in records),
                                 median_executed_correction_vs_control_mm=(
                                     float(np.median(corrections)) if corrections else None))
        by_side[arm] = dict(planned_pairs=len(selected), eligible_pairs=len(eligible), times=times)
    return dict(arms=by_arm, recovery=by_side)


def run(args):
    from collect import PushButtons, apply_delta, button_positions, delta_to, make_environment
    from demo_reset import reset_demo
    from diagnostic_runtime import open_policy
    from pyrep.errors import ConfigurationPathError, IKError
    from rlbench.backend.exceptions import (BoundaryError, DemoError, InvalidActionError,
                                           NoWaypointsError, TaskEnvironmentError, WaypointError)

    cases = []
    for order in args.orders:
        for index in range(args.layouts):
            path = args.data / args.split / f"order{order}_episode{index:05}.npz"
            cases.append((index, path, load_case(path, order)))
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("episodes.jsonl", "pairs.jsonl", "summary.json"):
        if (args.output / name).exists():
            raise FileExistsError(args.output / name)

    rows, pairs = [], []
    with open_policy(args, chunk_steps=1) as (policy, info), (
        args.output / "episodes.jsonl"
    ).open("x", encoding="utf-8") as episodes, (args.output / "pairs.jsonl").open("x", encoding="utf-8") as paired:
        env = make_environment(224)
        env.launch()
        try:
            env_task = env.get_task(PushButtons)
            task = env_task._task
            for index, path, case in cases:
                order = case["order"]
                axis = lateral_axis(case)

                def reset():
                    np.random.seed(case["seed"])
                    env_task.set_variation(order)
                    task.layout_scale = case["layout_scale"]
                    try:
                        demo = env_task.get_demos(1, live_demos=True, max_attempts=2)[0]
                        descriptions, obs = reset_demo(env_task, demo, order, ORDERS[order])
                    except RuntimeError as exc:
                        raise TaskEnvironmentError(f"Failed to restore {path.name}: {exc}") from exc
                    if descriptions[0] != case["instruction"] or not np.allclose(
                            button_positions(task), case["layout"], atol=1e-4, rtol=0):
                        raise TaskEnvironmentError(f"Restored layout/instruction mismatch: {path.name}")
                    return obs

                def predict(obs, first, seed):
                    return request_actions(policy, obs, case["instruction"], first, seed)[0]

                for seed in args.policy_seeds:
                    keys = dict(split=args.split, episode_id=path.stem, episode_index=index, order_id=order,
                                target_color=COLORS[ORDERS[order][0]], layout_seed=case["seed"],
                                policy_seed=seed, instruction=case["instruction"],
                                first_press_expert_frame=case["press_frame"], lateral_axis_xy=axis.tolist())
                    selected = {}
                    neutral_prefix = []
                    for arm, prefix, offset in conditions(case, args.offset_mm):
                        row = run_arm(case, arm, prefix, offset, axis, seed, args.horizon, args.measure_steps,
                                      reset=reset, predict=predict, expert_command=delta_to,
                                      step=lambda action: apply_delta(env_task, action), task=task,
                                      simulation_errors=(InvalidActionError, IKError, ConfigurationPathError,
                                                         BoundaryError, TaskEnvironmentError, WaypointError,
                                                         NoWaypointsError, DemoError),
                                      neutral_prefix=neutral_prefix if arm.startswith("middle") else None)
                        row.update(keys)
                        episodes.write(json.dumps(row, allow_nan=False) + "\n")
                        episodes.flush()
                        selected[arm] = row
                        rows.append(row)
                        print(f"{path.stem} seed={seed} {arm}: {row['end_reason']}", flush=True)
                    for arm in ("middle_left", "middle_right"):
                        shifted = selected[arm]
                        pair = paired_recovery(selected["middle"], shifted, axis,
                                               shifted["requested_offset_mm"], args.measure_steps)
                        pair.update(keys)
                        paired.write(json.dumps(pair, allow_nan=False) + "\n")
                        paired.flush()
                        pairs.append(pair)
        finally:
            env.shutdown()
    summary = dict(split=args.split, data_root=str(args.data.resolve()), checkpoint=str(args.checkpoint.resolve()),
                   orders=args.orders, layouts=args.layouts, policy_seeds=args.policy_seeds,
                   offset_mm=args.offset_mm, horizon=args.horizon, measure_steps=args.measure_steps,
                   prefix_tolerances=dict(max_frame_rgb_mae_0_to_255=1, max_xyz_mm=2, max_rotation_deg=1),
                   mem_length=info["mem_length"], gripper="closed", chunk_steps=1,
                   **summarize(rows, pairs, args.measure_steps))
    with (args.output / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")


def main():
    from diagnostic_runtime import add_policy_arguments

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, metavar="DATA_ROOT")
    parser.add_argument("output", type=Path, metavar="OUTPUT_DIR")
    add_policy_arguments(parser)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--orders", nargs="+", type=int, choices=range(6), default=[0, 2, 5])
    parser.add_argument("--layouts", type=int, default=1, help="Use the first N saved layouts per order")
    parser.add_argument("--policy-seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--offset-mm", type=float, default=20.0)
    parser.add_argument("--horizon", type=int, default=100, help="Maximum post-handoff policy actions in every arm")
    parser.add_argument("--measure-steps", type=int, default=5, help="Fixed post-handoff correction measurement step")
    args = parser.parse_args()
    if (args.layouts <= 0 or not 1 <= args.measure_steps <= args.horizon or
            not np.isfinite(args.offset_mm) or args.offset_mm <= 0):
        parser.error("Require positive layouts/offset and 1 <= measure-steps <= horizon")
    if (len(set(args.orders)) != len(args.orders) or len(set(args.policy_seeds)) != len(args.policy_seeds)
            or any(not 0 <= seed < 2**32 for seed in args.policy_seeds)):
        parser.error("Use distinct orders and distinct policy seeds in [0, 2**32)")
    run(args)


if __name__ == "__main__":
    main()
