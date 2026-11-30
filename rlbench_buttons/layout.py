"""Place button layouts and validate shared demonstration starts."""

import numpy as np


def check_shared_start(record, reference, order):
    if not np.allclose(record["layout"], reference["layout"], atol=1e-4, rtol=0):
        raise RuntimeError(f"Order {order}: planner reset produced a different button layout")
    if (not np.allclose(record["arm_joints"][0], reference["arm_joints"][0], atol=0.005, rtol=0)
            or not np.array_equal(record["gripper_closed"][0], reference["gripper_closed"][0])):
        raise RuntimeError(f"Order {order}: initial robot configuration differs")


def restrict_to_center(boundary, scale):
    if not 0.0 < scale <= 1.0:
        raise ValueError("Layout scale must be in (0, 1].")
    if scale == 1.0:
        return

    # The area weights still select the only region with probability one.
    (region,) = boundary._boundaries
    box = region._boundary_bbox
    x_margin = (box.max_x - box.min_x) * (1.0 - scale) / 2.0
    y_margin = (box.max_y - box.min_y) * (1.0 - scale) / 2.0
    region._boundary_bbox = type(box)(
        box.min_x + x_margin, box.max_x - x_margin,
        box.min_y + y_margin, box.max_y - y_margin,
        box.min_z, box.max_z,
    )
