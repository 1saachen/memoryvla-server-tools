"""Compare second-button prompts after the same expert first press and return."""

import argparse
from collections import Counter
import json
from pathlib import Path

if __package__:
    from .eval_closed_sequences import (COLORS, ORDERS, POLICY_SEED, classify_presses,
                                        open_worker, request_actions, returned_after_first)
    from .instructions import press_and_return_instruction
else:
    from eval_closed_sequences import (COLORS, ORDERS, POLICY_SEED, classify_presses,
                                       open_worker, request_actions, returned_after_first)
    from instructions import press_and_return_instruction


def handoff_ready(events, home_tick, at_home, home_error, first):
    return (at_home and home_error <= 0.005 and len(events) == 1 and events[0][1] == first
            and returned_after_first(events, home_tick))


def replay_to_home(env_task, expert, policy, instruction, target, layout, seed):
    import numpy as np
    from collect import apply_delta, button_positions, delta_to
    from collect_closed import MAX_OPEN_FRACTION, opening, preclose
    from demo_reset import reset_demo

    task = env_task._task
    reset_demo(env_task, expert, 0, ORDERS[0])
    obs = preclose(env_task)
    if not np.allclose(button_positions(task), layout, atol=1e-4, rtol=0):
        raise RuntimeError("Expert reset changed the held-out button positions")
    start = np.asarray(obs.gripper_pose[:3]).copy()
    task.order = target + tuple(color for color in range(3) if color not in target)
    for steps, frame in enumerate(expert[1:], 1):
        request_actions(policy, obs, instruction, steps == 1, seed)
        obs, _, done = apply_delta(env_task, delta_to(obs.gripper_pose, frame.gripper_pose, 0.0))
        if done or obs.gripper_open or opening(env_task) > MAX_OPEN_FRACTION:
            break
        error = np.linalg.norm(obs.gripper_pose[:3] - start)
        if handoff_ready(task.events, task.home_ticks.get(1), task._at_home, error, target[0]):
            return obs, steps, float(error * 1000)
    raise RuntimeError(f"Expert did not reach a valid handoff: {task.events=}, {task.home_ticks=}")


def roll_out(env_task, policy, obs, instruction, seed, target, max_actions):
    import numpy as np
    from collect import apply_delta
    from pyrep.errors import ConfigurationPathError, IKError
    from rlbench.backend.exceptions import InvalidActionError

    task = env_task._task
    trajectory = [{"step": 0, "xyz": obs.gripper_pose[:3].tolist()}]
    error, reason = None, "action_limit"
    for step in range(1, max_actions + 1):
        action, = request_actions(policy, obs, instruction, False, seed)
        row = {"step": step, "action": action, "commanded_xyz": (obs.gripper_pose[:3] + action[:3]).tolist()}
        trajectory.append(row)
        try:
            obs, _, done = apply_delta(env_task, action[:6] + [0.0])
        except (InvalidActionError, ConfigurationPathError, IKError) as exc:
            reason, error = "invalid_action", str(exc)
            break
        if obs.gripper_open:
            raise RuntimeError("Gripper reopened after handoff")
        row.update(xyz=obs.gripper_pose[:3].tolist(), button_displacement_mm=(1000 * task.displacement()).tolist())
        if len(task.events) > 1:
            _, correct = classify_presses(target, task.events)
            reason = "correct_press" if correct else "wrong_press"
            break
        if done:
            reason = "environment_terminated"
            break
    return trajectory, np.asarray([row["xyz"] for row in trajectory if "xyz" in row]), reason, error


def evaluate(args):
    import numpy as np
    from collect import PushButtons, make_environment

    paths = [args.test_dir / f"order0_episode{index:05}.npz" for index in args.layout_indices]
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    with open_worker(args) as policy, (args.output / "episodes.jsonl").open("x", encoding="utf-8") as log:
        env = make_environment(224)
        env.launch()
        try:
            env_task = env.get_task(PushButtons)
            task = env_task._task
            for index, path in zip(args.layout_indices, paths):
                with np.load(path, allow_pickle=False) as fixture:
                    seed, layout = int(fixture["seed"]), fixture["layout"]
                    if float(fixture["layout_scale"]) != 0.5 or tuple(fixture["order"]) != ORDERS[0]:
                        raise ValueError(f"Unexpected held-out fixture: {path}")
                np.random.seed(seed)
                task.layout_scale = 0.5
                env_task.set_variation(0)
                expert = env_task.get_demos(1, live_demos=True, max_attempts=2)[0]
                reference = None
                for second in ORDERS[0][1:]:
                    target = (ORDERS[0][0], second)
                    full_instruction = press_and_return_instruction(target)
                    for mode in ("sequence", "explicit_next"):
                        print(f"START {path.stem} {COLORS[second]} {mode}", flush=True)
                        obs, prefix, home_error = replay_to_home(
                            env_task, expert, policy, full_instruction, target, layout, POLICY_SEED + index)
                        image = np.asarray(obs.front_rgb, dtype=np.int16)
                        xyz = obs.gripper_pose[:3].copy()
                        if reference is None:
                            reference = (image, xyz, prefix)
                        rgb_gap = float(np.abs(image - reference[0]).mean())
                        xyz_gap = float(np.linalg.norm(xyz - reference[1]) * 1000)
                        if rgb_gap > 1 or xyz_gap > 2 or prefix != reference[2]:
                            raise RuntimeError(f"Unmatched handoff: {path.stem} {rgb_gap=:.3f} {xyz_gap=:.3f} {prefix=}")
                        instruction = (full_instruction if mode == "sequence"
                                       else press_and_return_instruction((second,)))
                        trace, poses, reason, error = roll_out(
                            env_task, policy, obs, instruction, POLICY_SEED + index, target, args.max_actions)
                        distance = 1000 * np.linalg.norm(poses[:, None, :2] - layout[None, :, :2], axis=2)
                        row = dict(fixture=path.stem, layout_seed=seed, policy_seed=POLICY_SEED + index,
                                   target=[COLORS[c] for c in target], mode=mode, instruction=instruction,
                                   prefix_instruction=full_instruction, expert_steps=prefix,
                                   home_error_mm=home_error, paired_rgb_gap=rgb_gap, paired_xyz_gap_mm=xyz_gap,
                                   layout=layout.tolist(), end_reason=reason, error=error, steps=len(trace) - 1,
                                   events=[(tick, COLORS[c]) for tick, c in task.events],
                                   closest_xy_mm=dict(zip(COLORS, distance.min(axis=0).round(2).tolist())),
                                   step20_xy_mm=(1000 * (poses[min(20, len(poses) - 1), :2] - poses[0, :2])).round(2).tolist())
                        log.write(json.dumps(dict(row, trajectory=trace)) + "\n")
                        log.flush()
                        results.append(row)
                        print("CASE", json.dumps(row), flush=True)
        finally:
            env.shutdown()
    report = dict(checkpoint=str(args.checkpoint), split="test", max_actions=args.max_actions,
                  mode_counts={mode: dict(Counter(row["end_reason"] for row in results if row["mode"] == mode))
                               for mode in ("sequence", "explicit_next")}, cases=results)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("RESULT", json.dumps(report["mode_counts"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("test-dir", "output", "checkpoint", "model-python", "model-repo"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--model-gpu", required=True)
    parser.add_argument("--layout-indices", type=int, nargs="+", choices=range(4, 8), default=[4, 5])
    parser.add_argument("--max-actions", type=int, default=160)
    args = parser.parse_args()
    if args.max_actions < 1 or len(args.layout_indices) != len(set(args.layout_indices)):
        parser.error("Provide a positive action limit and distinct layout indices")
    evaluate(args)


if __name__ == "__main__":
    main()
