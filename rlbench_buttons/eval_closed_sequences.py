"""Evaluate single-button retention and ordered two-button presses on held-out layouts."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from itertools import permutations
import json
import os
from pathlib import Path
import subprocess

if __package__:
    from .eval_buttons import CFG_SCALE, COLORS, DDIM_STEPS, ORDERS, POLICY_SEED, read_policy, request_actions
    from .instructions import press_and_return_instruction
else:
    from eval_buttons import CFG_SCALE, COLORS, DDIM_STEPS, ORDERS, POLICY_SEED, read_policy, request_actions
    from instructions import press_and_return_instruction


def classify_presses(target, events):
    first_ok = bool(events and events[0][1] == target[0] and
                    (len(events) == 1 or events[0][0] < events[1][0]))
    complete = (first_ok and len(events) == len(target)
                and tuple(color for _, color in events) == target
                and all(a[0] < b[0] for a, b in zip(events, events[1:])))
    return first_ok, complete


def returned_after_first(events, home_tick):
    return bool(events and home_tick is not None and events[0][0] < home_tick
                and (len(events) == 1 or home_tick < events[1][0]))


def returned_after_second(events, home_tick):
    return bool(len(events) == 2 and home_tick is not None and events[1][0] < home_tick)


def summarize_cases(rows, two_button):
    count = len(rows)
    first = sum(row["first_correct"] for row in rows)
    success = sum(row["success"] for row in rows)
    result = dict(episodes=count, first_correct=first, first_correct_pct=100 * first / count,
                  successes=success, success_rate_pct=100 * success / count,
                  end_reasons=dict(Counter(row["end_reason"] for row in rows)))
    return_mode = "return_after_first" in rows[0]
    press_complete = sum(row["press_sequence_correct"] for row in rows) if return_mode else success
    if return_mode:
        result.update(press_sequence_correct=press_complete,
                      return_after_correct_first=sum(row["first_correct"] and row["return_after_first"] for row in rows))
    if two_button:
        if return_mode:
            result["return_after_correct_second"] = sum(
                row["press_sequence_correct"] and row["return_after_second"] for row in rows)
        by_layout = defaultdict(list)
        for row in rows:
            by_layout[(row["layout_seed"], row["target"][0])].append(row)
        if any(len(group) != 2 or group[0]["target"][1] == group[1]["target"][1]
               for group in by_layout.values()):
            raise ValueError("Expected two distinct second-key prompts for each layout and first key")
        result.update(
            second_correct_given_first_pct=100 * press_complete / first if first else None,
            second_correct_after_first=press_complete,
            successes_with_return_home=sum(row["success"] and row["returned_home"] for row in rows),
            paired_second_choices=dict(
                both_correct=sum(all(row["success"] for row in group) for group in by_layout.values()),
                both_first_correct=sum(all(row["first_correct"] for row in group) for group in by_layout.values()),
                pairs=len(by_layout),
            ),
        )
    return result


@contextmanager
def open_worker(args):
    worker_env = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD" and not k.startswith("VGL_")}
    worker_env.update(CUDA_VISIBLE_DEVICES=args.model_gpu, TOKENIZERS_PARALLELISM="false")
    worker_env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(args.model_repo), worker_env.get("PYTHONPATH"))))
    cmd = [str(args.model_python), "-u", str(Path(__file__).with_name("eval_buttons.py").resolve()),
           "--policy-worker", str(args.checkpoint), "1", "256"]
    with subprocess.Popen(cmd, cwd=args.model_repo, env=worker_env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, encoding="utf-8", text=True, bufsize=1) as policy:
        try:
            model_info = read_policy(policy)
            if not model_info.get("ready") or model_info["mem_length"] != 256:
                raise RuntimeError(f"Unexpected policy startup response: {model_info}")
            yield policy
        finally:
            policy.stdin.close()
            if policy.poll() is None:
                policy.terminate()
                try:
                    policy.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    policy.kill()


def evaluate(args):
    import numpy as np
    from collect import PushButtons, apply_delta, button_positions, make_environment
    from collect_closed import opening, preclose
    from demo_reset import reset_demo
    from pyrep.errors import ConfigurationPathError, IKError
    from rlbench.backend.exceptions import InvalidActionError

    cases = [
        ("single", order, idx, (ORDERS[order][:1],), POLICY_SEED + order * 20 + idx)
        for order in range(6) for idx in range(4)
    ]
    # These four held-out layouts are beyond the original single-button subset.
    cases += [
        ("two", 0, idx, tuple(permutations(range(3), 2)), POLICY_SEED + idx)
        for idx in range(4, 8)
    ]
    fixtures = [(args.test_dir / f"order{order}_episode{idx:05}.npz", kind, order, targets, seed)
                for kind, order, idx, targets, seed in cases]
    for path, *_ in fixtures:
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = defaultdict(list)
    limits = dict(single=300, two=500) if args.press_and_return else dict(single=180, two=400)
    with open_worker(args) as policy, (args.output / "episodes.jsonl").open("x", encoding="utf-8") as stream:
        env = make_environment(224)
        env.launch()
        try:
            env_task = env.get_task(PushButtons)
            task = env_task._task
            for path, kind, order, targets, policy_seed in fixtures:
                with np.load(path, allow_pickle=False) as case:
                    layout_seed = int(case["seed"])
                    layout = case["layout"]
                    scale = float(case["layout_scale"])
                    if scale != 0.5 or tuple(case["order"]) != ORDERS[order]:
                        raise ValueError(f"{path}: unexpected test split metadata")
                np.random.seed(layout_seed)
                task.layout_scale = scale
                env_task.set_variation(order)
                demo = env_task.get_demos(1, live_demos=True, max_attempts=2)[0]
                start_rgb, start_xyz = None, None
                for target in targets:
                    reset_demo(env_task, demo, order, ORDERS[order])
                    obs = preclose(env_task)
                    if not np.allclose(button_positions(task), layout, atol=1e-4, rtol=0):
                        raise RuntimeError(f"{path}: restored button locations do not match")
                    task.order = target + tuple(color for color in range(3) if color not in target)
                    rgb = np.array(obs.front_rgb, dtype=np.int16)
                    xyz = np.array(obs.gripper_pose[:3], dtype=float)
                    if start_rgb is None:
                        start_rgb, start_xyz = rgb, xyz
                    rgb_gap = float(np.abs(rgb - start_rgb).mean())
                    xyz_gap = float(1000 * np.linalg.norm(xyz - start_xyz))
                    if rgb_gap > 1 or xyz_gap > 2:
                        raise RuntimeError(f"{path}: unmatched starting state: {rgb_gap=}, {xyz_gap=}")
                    gripper_open_fraction = opening(env_task)
                    parts = [f"the {COLORS[color]} button" for color in target]
                    instruction = (press_and_return_instruction(target) if args.press_and_return
                                   else "Press " + ", then ".join(parts) + ".")
                    error, end_reason = None, "action_limit"
                    for step in range(1, limits[kind] + 1):
                        action, = request_actions(policy, obs, instruction, step == 1, policy_seed)
                        try:
                            obs, _, done = apply_delta(env_task, action[:6] + [0.0])
                        except (InvalidActionError, ConfigurationPathError, IKError) as exc:
                            error, end_reason = str(exc), "invalid_action"
                            break
                        if obs.gripper_open:
                            raise RuntimeError(f"{path}: gripper reopened during evaluation")
                        events = task.events
                        if (tuple(color for _, color in events) != target[:len(events)]
                                or any(a[0] >= b[0] for a, b in zip(events, events[1:]))):
                            end_reason = "wrong_press"
                            break
                        if len(events) == len(target):
                            first_return = returned_after_first(events, task.home_ticks.get(1))
                            if args.press_and_return and kind == "two" and not first_return:
                                end_reason = "return_missing"
                                break
                            final_return = (first_return if kind == "single"
                                            else returned_after_second(events, task.home_ticks.get(2)))
                            if not args.press_and_return or (final_return and task._at_home):
                                end_reason = "success"
                                break
                        if done:
                            end_reason = "environment_terminated"
                            break
                    first, complete = classify_presses(target, task.events)
                    home = task.home_ticks.get(1)
                    returned = returned_after_first(task.events, home)
                    returned_home = len(task.events) >= 2 and returned
                    row = dict(task=kind, fixture=path.stem, target=target, instruction=instruction,
                               layout_seed=layout_seed, policy_seed=policy_seed, steps=step, first_correct=first,
                               success=complete and end_reason == "success", press_events=task.events,
                               returned_home=returned_home, home_after_first_tick=home, end_reason=end_reason,
                               error=error, initial_rgb_mae=rgb_gap, initial_xyz_gap_mm=xyz_gap,
                               initial_open_fraction=gripper_open_fraction)
                    if args.press_and_return:
                        final_home = task.home_ticks.get(2)
                        row.update(return_after_first=returned, press_sequence_correct=complete,
                                   home_after_second_tick=final_home,
                                   return_after_second=returned_after_second(task.events, final_home))
                    print(json.dumps(row), file=stream, flush=True)
                    print(f"{kind} {path.stem} {target}: {end_reason}, first_correct={first}", flush=True)
                    rows[kind].append(row)
        finally:
            env.shutdown()
    report = dict(checkpoint=str(args.checkpoint), data=str(args.test_dir.resolve()), split="test",
                  model_gripper="physically_preclosed_and_held", mem_length=256, chunk_steps=1,
                  precision="fp32", cfg_scale=CFG_SCALE, ddim_steps=DDIM_STEPS,
                  max_actions=limits,
                  press_threshold_mm=3.0, single=summarize_cases(rows["single"], False),
                  two=summarize_cases(rows["two"], True))
    if args.press_and_return:
        report.update(press_and_return=True, returns_per_button=True)
    temporary = args.output / "summary.json.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output / "summary.json")
    print("RESULT", json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("test-dir", "output", "checkpoint", "model-python", "model-repo"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--model-gpu", required=True)
    parser.add_argument("--press-and-return", action="store_true",
                        help="Require a return to the starting pose after every press")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
