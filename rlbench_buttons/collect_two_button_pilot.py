"""Record closed-gripper two-button demonstrations on the single-button training layouts.

Run beside the previously validated collect_closed.py using its sim.sh launcher.
"""

import argparse
from bisect import bisect_left
from pathlib import Path

if __package__:
    from .instructions import press_and_return_instruction
else:
    from instructions import press_and_return_instruction


def validate_press_sequence(order, events, home_ticks, ticks, *, final_return=False):
    if len(events) != 2 or tuple(color for _, color in events) != order or events[0][0] >= events[1][0]:
        raise ValueError(f"Expected ordered, distinct presses {order}, found {events}")
    first_tick, second_tick = (tick for tick, _ in events)
    home_tick = home_ticks.get(1)
    if home_tick is None or not first_tick < home_tick < second_tick:
        raise ValueError(f"Expected a return home between presses, found {home_ticks}")
    if final_return:
        final_tick = home_ticks.get(2)
        if final_tick != ticks[-1] or second_tick > ticks[-2]:
            raise ValueError(f"Expected a distinct final return after the second press, found {home_ticks}")
    elif not ticks[-2] < second_tick <= ticks[-1]:
        raise ValueError(f"Missing initial frame or second press outside the terminal action: {events}")
    if not ticks[0] < first_tick:
        raise ValueError(f"Missing initial frame before the first press: {events}")
    first, home, second = (bisect_left(ticks, tick) for tick in (first_tick, home_tick, second_tick))
    if not first < home < second:
        raise ValueError("Expected separate recorded frames for first press, home and second press")
    return first, home, second


def record_episode(env_task, order, seed, reference, rgb_reference, *, press_and_return=False, single=False):
    import numpy as np
    from collect import (COLORS, ORDERS, PRESS, RELEASE, apply_delta, button_positions,
                         check_shared_start, delta_to)
    from collect_closed import MAX_OPEN_FRACTION, opening, preclose
    from demo_reset import reset_demo

    task = env_task._task
    expected = ORDERS[order]
    target = expected[:1] if single else expected[:2]
    np.random.seed(seed)
    task.layout_scale = float(reference["layout_scale"])
    env_task.set_variation(order)
    expert = env_task.get_demos(1, live_demos=True, max_attempts=2)[0]
    _, _ = reset_demo(env_task, expert, order, expected)
    obs = preclose(env_task)
    layout = button_positions(task)
    if not np.allclose(layout, reference["layout"], atol=1e-4, rtol=0):
        raise RuntimeError("The restored button positions differ from the single-button layout")
    rgb_error = float(np.abs(obs.front_rgb.astype(np.int16) - rgb_reference).mean())
    xyz_error = float(1000 * np.linalg.norm(obs.gripper_pose[:3] - reference["pose"][0, :3]))
    if rgb_error > 1.0 or xyz_error > 2.0:
        raise RuntimeError(f"Initial view or pose differs: RGB MAE={rgb_error:.3f}, XYZ={xyz_error:.2f} mm")

    images, poses, joints, openings, closed, ticks, actions = [], [], [], [], [], [], []

    def record(frame):
        fraction = opening(env_task)
        if frame.gripper_open or fraction > MAX_OPEN_FRACTION:
            raise RuntimeError(f"Gripper opened during replay: {fraction:.3f}")
        images.append(np.array(frame.front_rgb, dtype=np.uint8))
        poses.append(np.array(frame.gripper_pose, dtype=np.float32))
        joints.append(np.array(frame.joint_positions, dtype=np.float32))
        openings.append(fraction)
        closed.append([1.0 - float(frame.gripper_open)])
        ticks.append(task.tick)

    record(obs)
    for frame in expert[1:]:
        action = delta_to(obs.gripper_pose, frame.gripper_pose, 0.0)
        obs, _, done = apply_delta(env_task, action)
        actions.append(action)
        record(obs)
        if done or len(task.events) > len(target):
            break
        if len(task.events) == len(target):
            if not press_and_return:
                break
            # Finish safely inside the 12 mm simulator tolerance.
            if task._at_home and np.linalg.norm(poses[-1][:3] - poses[0][:3]) <= 0.005:
                break
    if len(actions) < 16 or any(b <= a for a, b in zip(ticks, ticks[1:])):
        raise RuntimeError(f"Invalid replay length or timestamps: {len(actions)} actions")
    displacement = task.displacement()
    if press_and_return and (not task._at_home or np.any(displacement > RELEASE)
                             or np.linalg.norm(poses[-1][:3] - poses[0][:3]) > 0.005):
        raise RuntimeError("The arm has not returned to the starting position with the buttons released")
    if single:
        if (tuple(color for _, color in task.events) != target
                or not ticks[0] < task.events[0][0] <= ticks[-2]):
            raise RuntimeError(f"Expected one press of {target} before the final return, found {task.events}")
        press_indices = [bisect_left(ticks, task.events[0][0])]
        home_indices = [0, len(actions)]
    else:
        home_ticks = dict(task.home_ticks)
        if press_and_return:
            home_ticks[2] = ticks[-1]
        try:
            first, home, second = validate_press_sequence(target, task.events, home_ticks, ticks,
                                                          final_return=press_and_return)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        press_indices = [first, second]
        home_indices = [0, home, len(actions)] if press_and_return else [0, home]
    if not press_and_return and displacement[expected[1]] < PRESS:
        raise RuntimeError("The second button is not down in the terminal observation")
    instruction = press_and_return_instruction(target) if press_and_return else (
        f"Press the {COLORS[target[0]]} button, then the {COLORS[target[1]]} button.")
    result = dict(
        image=np.stack(images), pose=np.stack(poses), arm_joints=np.stack(joints),
        gripper_open_fraction=np.asarray(openings, np.float32), gripper_closed=np.asarray(closed, np.float32),
        action=np.asarray(actions, np.float32), sim_ticks=np.asarray(ticks), press_events=np.asarray(task.events),
        press_indices=np.asarray(press_indices), home_indices=np.asarray(home_indices),
        instruction=np.asarray(instruction), order=np.asarray(target), layout=layout,
        layout_scale=reference["layout_scale"], shared_layout=np.asarray(not single),
        terminal_displacement_mm=1000 * displacement,
        initial_rgb_mae=rgb_error, initial_xyz_gap_mm=xyz_error,
    )
    check_shared_start(result, reference, order)
    return result


def collect_single_returns(args, env_task):
    import numpy as np
    from collect import ORDERS, save_episode
    from collect_closed import ERRORS

    for index in range(args.start, args.start + args.layouts):
        for order, expected in enumerate(ORDERS):
            name = f"replay_order{order}_episode{index:05}.npz"
            source, output = args.single_train / name, args.output / name
            if output.is_file():
                continue
            with np.load(source, allow_pickle=False) as saved:
                reference = {k: saved[k] for k in ("layout", "layout_scale", "pose", "arm_joints", "gripper_closed")}
                rgb = saved["image"][0].astype(np.int16)
                seed = int(saved["seed"])
                if tuple(saved["order"]) != expected[:1]:
                    raise ValueError(f"{source}: wrong first color")
            for attempt in range(2):
                try:
                    record = record_episode(env_task, order, seed, reference, rgb, press_and_return=True, single=True)
                except ERRORS as exc:
                    if attempt == 1:
                        raise RuntimeError(f"{source}: single-button return replay failed twice") from exc
                    print(f"Retrying {source.name}: {exc}", flush=True)
                else:
                    save_episode(output, record, seed, (seed, 1, 224), False)
                    break
    print(f"PASS: {len(ORDERS) * args.layouts} extra single-button returns", flush=True)


def main():
    import numpy as np
    from collect import ORDERS, PushButtons, make_environment, save_episode
    from collect_closed import ERRORS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("single_train", type=Path, help="Closed single-button NPZ directory")
    parser.add_argument("output", type=Path, help="New directory for two-button NPZs")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--layouts", type=int, default=5)
    parser.add_argument("--allow-skips", action="store_true",
                        help="Keep complete six-order groups when a layout cannot be replayed")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--press-and-return", action="store_true", help="Record a return after both presses")
    parser.add_argument("--single-returns", action="store_true", help="Replay the independent single-button layouts")
    args = parser.parse_args()
    if args.start < 0 or args.layouts < 1:
        parser.error("Require a nonnegative start and a positive layout count")
    sources = [
        args.single_train / f"new_order0_episode{index:05}.npz"
        for index in range(args.start, args.start + args.layouts)
    ]
    for source in sources:
        if not args.single_returns and not source.is_file():
            raise FileNotFoundError(source)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    env = make_environment(224)
    env.launch()
    failures = []
    completed = 0
    try:
        env_task = env.get_task(PushButtons)
        if args.single_returns:
            collect_single_returns(args, env_task)
            return
        for index, source in enumerate(sources, start=args.start):
            outputs = [args.output / f"pair{order}_episode{index:05}.npz"
                       for order in range(len(ORDERS))]
            for path in outputs:
                if path.is_file():
                    with np.load(path, allow_pickle=False) as saved:
                        if (len(saved["home_indices"]) == 3) != args.press_and_return:
                            raise ValueError(f"{path}: existing demonstration uses a different return mode")
            if all(path.is_file() for path in outputs):
                completed += 1
                print(f"VERIFIED layout={index} pairs={len(outputs)} (existing)", flush=True)
                continue
            with np.load(source, allow_pickle=False) as saved:
                reference = {k: saved[k] for k in ("layout", "layout_scale", "pose", "arm_joints", "gripper_closed")}
                rgb = saved["image"][0].astype(np.int16)
                seed = int(saved["seed"])
            group = []
            failed_orders = []
            for order, expected in enumerate(ORDERS):
                for attempt in range(1, 3):
                    try:
                        row = record_episode(env_task, order, seed, reference, rgb,
                                             press_and_return=args.press_and_return)
                    except ERRORS as exc:
                        print(f"Layout {index} seed={seed} pair={expected[:2]} attempt={attempt}: {exc}", flush=True)
                    else:
                        group.append((order, row))
                        break
                else:
                    failed_orders.append(expected[:2])
            if len(group) == len(ORDERS):
                for order, row in group:
                    if not outputs[order].exists():
                        save_episode(outputs[order], row, seed, (seed, 1, 224), False)
                print(f"VERIFIED layout={index} seed={seed} pairs={len(group)}", flush=True)
                completed += 1
            else:
                failures.append((index, failed_orders))
                print(f"SKIPPED layout={index} seed={seed} failed_pairs={failed_orders}", flush=True)
    finally:
        env.shutdown()
    if failures and not args.allow_skips:
        raise RuntimeError(f"Some shared layouts did not yield all six pairs: {failures}")
    if failures:
        print(f"DONE: {completed}/{args.layouts} layouts, {len(ORDERS) * completed} verified demonstrations", flush=True)
    else:
        print(f"PASS: {completed} layouts, {len(ORDERS) * completed} verified demonstrations", flush=True)


if __name__ == "__main__":
    main()
