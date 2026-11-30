"""Compare paired autonomous hand trajectories at the first expert-confirmed color split."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

if __package__:
    from .eval_buttons import ORDERS
else:
    from eval_buttons import ORDERS


def expert_geometry(data_dir, case):
    """Recover each expert's displacement along the axis; both may move to the same side."""
    reference = case["expert"]
    horizon = reference["confirmed_step"]
    axis = np.asarray(reference["axis_xy"], dtype=float)
    starts, targets, projections = [], [], []
    for order, episode_id in zip(case["orders"], case["episode_ids"]):
        expected_id = f"order{order}_episode{case['episode_index']:05}"
        if episode_id != expected_id:
            raise ValueError(f"Expected {expected_id}, found {episode_id}")
        with np.load(data_dir / f"{episode_id}.npz", allow_pickle=False) as demo:
            if int(demo["seed"]) != case["layout_seed"] or tuple(demo["order"]) != ORDERS[order]:
                raise ValueError(f"{episode_id}: layout seed or saved order differs from reference")
            poses = demo["pose"]
            start = 1000 * poses[0, :3].astype(float)
            end_xy = 1000 * poses[horizon, :2].astype(float)
            target = 1000 * demo["layout"][ORDERS[order][0], :2].astype(float)
        starts.append(start)
        targets.append(target)
        projections.append(float((end_xy - start[:2]) @ axis))
    separation = targets[0] - targets[1]
    length = np.linalg.norm(separation)
    if length <= 0 or not np.allclose(separation / length, axis, atol=1e-3, rtol=0):
        raise ValueError("Target geometry differs from the expert reference")
    gap = projections[0] - projections[1]
    if gap <= 0 or not np.isclose(gap, reference["confirmed_displacement_projection_mm"], atol=0.01):
        raise ValueError("Expert separation at the confirmed step differs from the saved demonstrations")
    return axis, starts, targets, projections


def compare_pair(rows, geometry, horizon, min_response_mm, max_start_gap_mm, max_rgb_mae):
    if any(row is None for row in rows):
        return {"outcome": "unresolved_missing_rollout"}
    rgb_errors = [r.get("reset_rgb_mad_vs_saved") for r in rows]
    metadata = dict(end_reasons=[r["end_reason"] for r in rows],
                    executed_steps=[r["policy_steps_executed"] for r in rows],
                    first_touches=[r["first_touch"] for r in rows], reset_rgb_mad_vs_saved=rgb_errors)
    if any(r["policy_steps_executed"] < horizon for r in rows):
        return dict(metadata, outcome="unresolved_horizon_not_reached")
    if any(v is None or not np.isfinite(v) or v > max_rgb_mae for v in rgb_errors):
        return dict(metadata, outcome="unresolved_unmatched_start_rgb")
    axis, expert_starts, targets, expert_proj = geometry
    starts, ends = [], []
    for row in rows:
        xyz = np.asarray(row["policy_xyz_mm"], dtype=float)
        if xyz.shape != (row["policy_steps_executed"] + 1, 3) or not np.isfinite(xyz).all():
            raise ValueError(f"{row['episode_id']}: invalid executed pose trace")
        starts.append(xyz[0])
        ends.append(xyz[horizon])
    start_gap = float(np.linalg.norm(starts[0] - starts[1]))
    start_errors = [float(np.linalg.norm(start - expert)) for start, expert in zip(starts, expert_starts)]
    metadata.update(paired_start_gap_mm=start_gap, start_error_from_expert_mm=start_errors)
    if max(start_gap, *start_errors) > max_start_gap_mm:
        return dict(metadata, outcome="unresolved_unmatched_starts")

    model_proj = [float((end[:2] - start[:2]) @ axis) for start, end in zip(starts, ends)]
    pair_gap = model_proj[0] - model_proj[1]
    midpoint = sum(expert_proj) / 2
    margins = [model_proj[0] - midpoint, midpoint - model_proj[1]]
    sides = ["own_expert_side" if m >= min_response_mm else "other_expert_side"
             if m <= -min_response_mm else "near_midpoint" for m in margins]
    progress = [float(np.linalg.norm(start[:2] - target) - np.linalg.norm(end[:2] - target))
                for start, end, target in zip(starts, ends, targets)]
    if abs(pair_gap) < min_response_mm:
        outcome = "unresolved_weak_relative_response"
    elif "near_midpoint" in sides:
        outcome = "unresolved_near_expert_midpoint"
    else:
        outcome = ("neither", "one", "both")[sides.count("own_expert_side")] + "_on_own_expert_side"
    return dict(metadata, outcome=outcome, relative_projection_mm=pair_gap,
                relative_direction=("weak" if abs(pair_gap) < min_response_mm else
                                    "toward_assigned_colors" if pair_gap > 0 else "reversed"),
                actual_projections_mm=model_proj, expert_projections_mm=expert_proj,
                own_expert_side_margins_mm=margins, sides=sides, own_target_xy_progress_mm=progress)


def compare_runs(data_root, first_color_dir, recovery_dir, min_response_mm=1.0, max_start_gap_mm=2.0):
    if not np.isfinite([min_response_mm, max_start_gap_mm]).all() or min(min_response_mm, max_start_gap_mm) <= 0:
        raise ValueError("Distance tolerances must be finite and positive")
    expert_run = json.loads((first_color_dir / "summary.json").read_text(encoding="utf-8"))
    recovery = json.loads((recovery_dir / "summary.json").read_text(encoding="utf-8"))
    split = recovery["split"]
    if split != expert_run["split"] or Path(recovery["data_root"]) / split != Path(expert_run["data"]):
        raise ValueError("The reference and recovery runs used different splits or datasets")
    if expert_run["checkpoint"] and expert_run["checkpoint"] != recovery["checkpoint"]:
        raise ValueError("The reference policy and recovery runs used different checkpoints")
    if expert_run.get("policy_info") and expert_run["policy_info"]["mem_length"] != recovery["mem_length"]:
        raise ValueError("The reference policy and recovery runs used different memory capacities")
    seeds = recovery["policy_seeds"]
    rows = {}
    with (recovery_dir / "episodes.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["arm"] != "start":
                continue
            key = (row["episode_index"], row["order_id"], row["policy_seed"])
            if row["split"] != split or key in rows or row["policy_seed"] not in seeds:
                raise ValueError(f"Inconsistent or duplicate autonomous rollout {key}")
            rows[key] = row

    results = []
    for case in expert_run["cases"]:
        index, orders = case["episode_index"], case["orders"]
        if len(orders) != 2 or len(case["episode_ids"]) != 2 or ORDERS[orders[0]][0] == ORDERS[orders[1]][0]:
            raise ValueError("Each calibration case must compare two distinct first colors")
        horizon = case.get("expert", {}).get("confirmed_step")
        geometry = expert_geometry(data_root / split, case) if horizon is not None else None
        for seed in seeds:
            item = dict(episode_index=index, episode_ids=case["episode_ids"], orders=orders,
                        layout_seed=case.get("layout_seed"), policy_seed=seed, confirmed_step=horizon)
            if horizon is None:
                item.update(outcome="unresolved_expert_reference", reference_status=case["status"])
            else:
                pair = [rows.get((index, order, seed)) for order in orders]
                for episode_id, row in zip(case["episode_ids"], pair):
                    if row is not None and (row["episode_id"] != episode_id or row["layout_seed"] != case["layout_seed"]):
                        raise ValueError(f"{episode_id}: recovery episode ID or layout seed differs")
                item.update(compare_pair(pair, geometry, horizon, min_response_mm, max_start_gap_mm,
                                         expert_run["max_start_rgb_mae"]))
            results.append(item)
    return dict(split=split, data_root=str(data_root.resolve()), checkpoint=recovery["checkpoint"],
                policy_seeds=seeds, min_response_mm=min_response_mm, max_start_gap_mm=max_start_gap_mm,
                max_start_rgb_mae=expert_run["max_start_rgb_mae"],
                side_definition="Each hand displacement is compared with the midpoint of the two expert "
                                "displacements on the target axis, at the same number of executed actions.",
                layout_count=len(expert_run["cases"]), layout_seed_pairs=len(results),
                outcome_counts=dict(Counter(r["outcome"] for r in results)), cases=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Shared-layout NPZ root containing the split")
    parser.add_argument("--first-color", type=Path, required=True, help="diagnose_first_color.py output")
    parser.add_argument("--recovery", type=Path, required=True, help="diagnose_recovery.py output")
    parser.add_argument("--output", type=Path, required=True, help="Directory for a new summary.json")
    parser.add_argument("--min-response-mm", type=float, default=1.0,
                        help="Minimum absolute relative response and margin from the expert midpoint")
    parser.add_argument("--max-start-gap-mm", type=float, default=2.0,
                        help="Maximum pairwise and rollout-to-demo starting XYZ difference")
    args = parser.parse_args()
    report = compare_runs(args.data, args.first_color, args.recovery, args.min_response_mm, args.max_start_gap_mm)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["outcome_counts"]), flush=True)


if __name__ == "__main__":
    main()
