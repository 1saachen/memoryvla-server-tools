"""Instruction templates for the button tasks."""

COLORS = ("blue", "green", "pink")


def paper_instruction(order):
    first, second, third = (COLORS[index] for index in order)
    return f"Push the {first}, {second}, and {third} buttons in sequence"


def press_and_lift_instruction(order):
    first = COLORS[order[0]]
    if len(order) == 1:
        return f"Press the {first} button, then lift the gripper."
    second = COLORS[order[1]]
    return f"Press the {first} button, lift the gripper, then press the {second} button."
