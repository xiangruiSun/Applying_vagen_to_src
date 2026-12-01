"""
Prompt templates for the SRC suturing environment.
"""

from __future__ import annotations

from typing import List, Optional

_FORMAT_INSTRUCTIONS = {
    "free_think": (
        "You need to think first, then give your answer. Respond in this format:\n"
        "<think>...</think><answer>{action_example}</answer>"
    ),
    "wm": (
        "Describe your perception, explain your reasoning, predict the next state, and "
        "then give the action. Respond in this exact order:\n"
        "<perception>...</perception><reasoning>...</reasoning>"
        "<prediction>...</prediction><answer>{action_example}</answer>"
    ),
}

_ROBOT_DESCRIPTION = """\
You are controlling a simulated da Vinci surgical robot (Surgical Robotics Challenge) performing a suturing subtask. \
There are two patient-side manipulators: PSM1 (left arm) and PSM2 (right arm). Each turn you command the ACTIVE arm only.

Action Space Guide
1. move(dx, dy, dz)             # translate the active gripper by (dx, dy, dz) millimetres in its robot base frame
2. rotate(droll, dpitch, dyaw)  # rotate the active gripper by roll/pitch/yaw increments in degrees
3. gripper(open) / gripper(close)

Hints:
1. Each move is limited to {max_move_mm} mm per axis and each rotate to {max_rotate_deg} degrees per axis; larger values are clipped.
2. Poses are reported as (x, y, z) in millimetres and (roll, pitch, yaw) in degrees, in the active arm's base frame.
3. Use large moves when far from the target and small corrections when close.
4. The task succeeds when the gripper is within {trans_tol_mm:g} mm and {angle_tol_deg:g} degrees of the target{jaw_hint}.

Example:
Gripper pose: position (12.0, -30.5, -85.0) mm, orientation (-200.0, 3.0, 110.0) deg, jaw 0.80
Target pose:  position (20.0, -25.0, -95.0) mm, orientation (-195.0, 0.0, 115.0) deg
Answer: move(8, 5.5, -10)|rotate(5, -3, 5)"""


# Compact prompt: the observation is the offset to the target (the number the action
# consumes) and the reply is the action alone. The no_concat harness sends every turn as
# its own conversation, so nothing of an earlier reply is carried over: the only part of
# a reply that reaches the next turn is the executed <answer>, echoed as "Last action".
#
# Two switches turn it into the compact world-model prompts:
#   obs_mode  offset  the observation is the offset (target minus gripper)
#             pose    the observation is the gripper pose and the target pose; the offset
#                     has to be worked out (state estimation is then a real step)
#   reason    none    <answer> only
#             se      <perception> (the current offset) before the answer
#             tp      <prediction> (the offset after the actions) before the answer
#             wm      both, in VAGEN's order perception -> prediction -> answer
# The sections use the closed sentence of state_reward.py, so they are scored by the
# same deterministic parser.
#
# `variant` rewords the system prompt and the observation labels and leaves the action
# syntax alone: "default" is the wording the 2026-11-25 checkpoints were trained on,
# p1..p3 are training paraphrases, "heldout" is never trained on.
OBS_MODES = ("offset", "pose")
REASON_MODES = ("none", "se", "tp", "wm")
REASON_SECTIONS = {"none": (), "se": ("perception",), "tp": ("prediction",), "wm": ("perception", "prediction")}

_SENTENCE = "offset position (dx, dy, dz) mm, orientation (droll, dpitch, dyaw) deg, jaw open"

_VARIANTS = {
    "default": {
        "intro": "You control the active arm of a simulated da Vinci surgical robot. Task: {instruction}",
        "offset_rule": "Each turn you get the offset from the gripper to the target (target minus gripper). "
                       "Output actions that cancel it.",
        "pose_rule": "Each turn you get the gripper pose and the target pose. The offset is target minus "
                     "gripper, number by number. Output actions that cancel it.",
        "actions": "Actions:",
        "limits": "Up to {max_actions} actions per turn, separated by '{action_sep}'. Larger values are "
                  "clipped, so a far target takes several turns.",
        "success": "Success: within {trans_tol_mm:g} mm and {angle_tol_deg:g} deg of the target{jaw_hint}.{close_hint}",
        "close_hint": " Close the gripper in the turn whose motion reaches the target.",
        "offset": "Offset", "gripper": "Gripper", "target": "Target", "last": "Last action",
        "position": "position", "orientation": "orientation", "jaw": "jaw",
    },
    "p1": {
        "intro": "You are the controller of one arm of a da Vinci surgical robot in simulation. Goal: {instruction}",
        "offset_rule": "Every turn shows how far the target is from the gripper (target minus gripper). "
                       "Choose actions that remove this difference.",
        "pose_rule": "Every turn shows the pose of the gripper and the pose of the target. Their difference, "
                     "target minus gripper for each number, is what your actions must remove.",
        "actions": "Available actions:",
        "limits": "At most {max_actions} actions in one turn, joined by '{action_sep}'. Values above the "
                  "limits are cut down to them, so distant targets need more than one turn.",
        "success": "The task is solved once the gripper is within {trans_tol_mm:g} mm and {angle_tol_deg:g} deg "
                   "of the target{jaw_hint}.{close_hint}",
        "close_hint": " Close the gripper in the same turn in which your motion arrives at the target.",
        "offset": "Difference", "gripper": "Gripper pose", "target": "Target pose", "last": "Previous action",
        "position": "position", "orientation": "orientation", "jaw": "jaw",
    },
    "p2": {
        "intro": "Surgical robot control (simulated da Vinci, one active arm). {instruction}",
        "offset_rule": "Input per turn: the target pose relative to the gripper (target minus gripper). "
                       "Reply with the actions that bring it to zero.",
        "pose_rule": "Input per turn: the gripper pose and the target pose. Subtract gripper from target, "
                     "number by number, and reply with the actions that bring that to zero.",
        "actions": "Commands:",
        "limits": "No more than {max_actions} commands per turn, separated by '{action_sep}'. Anything beyond "
                  "the limits is clipped; if the target is far, continue next turn.",
        "success": "Done when within {trans_tol_mm:g} mm and {angle_tol_deg:g} deg of the target{jaw_hint}.{close_hint}",
        "close_hint": " Only close the gripper in the turn that reaches the target.",
        "offset": "Relative target", "gripper": "Gripper now", "target": "Target", "last": "Last command",
        "position": "position", "orientation": "orientation", "jaw": "jaw",
    },
    "p3": {
        "intro": "This is a suturing simulation with a da Vinci robot; you move its active arm. {instruction}",
        "offset_rule": "You are told, each turn, the target minus the gripper for every pose number. "
                       "Cancel it with your actions.",
        "pose_rule": "You are told, each turn, where the gripper is and where the target is. Work out target "
                     "minus gripper for every pose number and cancel it with your actions.",
        "actions": "You can use:",
        "limits": "Give up to {max_actions} actions per turn with '{action_sep}' between them. Each value is "
                  "clipped to its limit, so a far target takes several turns.",
        "success": "You succeed when the gripper is within {trans_tol_mm:g} mm and {angle_tol_deg:g} deg of the "
                   "target{jaw_hint}.{close_hint}",
        "close_hint": " The gripper should be closed in the turn whose motion gets there.",
        "offset": "To target", "gripper": "Gripper", "target": "Goal", "last": "Action before",
        "position": "position", "orientation": "orientation", "jaw": "jaw",
    },
    "heldout": {
        "intro": "A da Vinci patient-side manipulator in a simulator is under your command. Objective: {instruction}",
        "offset_rule": "At every turn the remaining displacement is reported: the target pose minus the pose "
                       "of the gripper. Issue actions that drive it to zero.",
        "pose_rule": "At every turn the pose of the gripper and the pose of the target are reported. The "
                     "remaining displacement is the target minus the gripper, component by component; issue "
                     "actions that drive it to zero.",
        "actions": "Action set:",
        "limits": "A turn may contain up to {max_actions} actions, with '{action_sep}' as the separator. "
                  "Values over the limits are truncated, which means a distant target needs several turns.",
        "success": "The objective is met within {trans_tol_mm:g} mm and {angle_tol_deg:g} deg of the "
                   "target{jaw_hint}.{close_hint}",
        "close_hint": " Shut the gripper during the turn in which the motion gets to the target.",
        "offset": "Remaining displacement", "gripper": "Gripper pose", "target": "Target pose",
        "last": "Action just executed",
        "position": "translation", "orientation": "rotation", "jaw": "gripper",
    },
}
PROMPT_VARIANTS = tuple(_VARIANTS)

_REPLY = {
    "none": "Reply with only <answer>...</answer>.",
    "se": "First state the current offset, then act. Reply with only\n"
          "<perception>" + _SENTENCE + "</perception><answer>...</answer>",
    "tp": "First state the offset that will remain after your actions (values over the limits are clipped; "
          "the jaw is closed if you close it), then act. Reply with only\n"
          "<prediction>" + _SENTENCE + "</prediction><answer>...</answer>",
    "wm": "First state the current offset, then the offset that will remain after your actions (values over "
          "the limits are clipped; the jaw is closed if you close it), then act. Reply with only\n"
          "<perception>" + _SENTENCE + "</perception><prediction>" + _SENTENCE + "</prediction><answer>...</answer>",
}


def _fmt(values, decimals: int = 1) -> str:
    return ", ".join(f"{float(v):.{decimals}f}" for v in values)


def compact_system_prompt(
    instruction: str,
    max_actions_per_step: int,
    action_sep: str,
    max_move_mm: float,
    max_rotate_deg: float,
    trans_tol_mm: float,
    angle_tol_deg: float,
    needs_jaw_close: bool,
    expert_hint: bool = False,
    obs_mode: str = "offset",
    reason: str = "none",
    variant: str = "default",
) -> str:
    v = _VARIANTS[variant]
    jaw_hint = " with the jaw closed" if needs_jaw_close else ""
    lines = [
        v["intro"].format(instruction=instruction),
        v["offset_rule"] if obs_mode == "offset" else v["pose_rule"],
        v["actions"],
        f"move(dx, dy, dz)             # millimetres, at most {max_move_mm:g} per axis",
        f"rotate(droll, dpitch, dyaw)  # roll/pitch/yaw in degrees, at most {max_rotate_deg:g} per axis",
        "gripper(open) / gripper(close)",
        v["limits"].format(max_actions=max_actions_per_step, action_sep=action_sep),
        v["success"].format(trans_tol_mm=trans_tol_mm, angle_tol_deg=angle_tol_deg, jaw_hint=jaw_hint,
                            close_hint=v["close_hint"] if needs_jaw_close else ""),
    ]
    if expert_hint:
        lines.append("An 'Expert hint' line gives the action an expert demonstration took from the most similar state.")
    lines.append(_REPLY[reason])
    # One worked example, in range of the default limits.
    off = [8.0, 5.5, -10.0, 5.0, -3.0, 5.0]
    grip = [12.0, -30.5, -85.0, -200.0, 3.0, 110.0]
    tail = f"{action_sep}gripper(close)" if needs_jaw_close else ""
    example_obs = compact_observation_text(
        offset=off, jaw_open=True, action_sep=action_sep, obs_mode=obs_mode, variant=variant,
        gripper_pose=grip, target_pose=[g + o for g, o in zip(grip, off)],
    )
    reply = ""
    if "perception" in REASON_SECTIONS[reason]:
        reply += f"<perception>offset position ({_fmt(off[:3])}) mm, orientation ({_fmt(off[3:])}) deg, jaw open</perception>"
    if "prediction" in REASON_SECTIONS[reason]:
        reply += ("<prediction>offset position (0.0, 0.0, 0.0) mm, orientation (0.0, 0.0, 0.0) deg, jaw "
                  f"{'closed' if needs_jaw_close else 'open'}</prediction>")
    reply += f"<answer>move({_fmt(off[:3])}){action_sep}rotate({_fmt(off[3:])}){tail}</answer>"
    lines += ["", "Example:", example_obs, reply]
    return "\n".join(lines)


def compact_observation_text(
    offset: List[float],
    jaw_open: bool,
    valid_actions: Optional[List[str]] = None,
    expert_hint: str = "",
    action_sep: str = "|",
    obs_mode: str = "offset",
    variant: str = "default",
    gripper_pose: Optional[List[float]] = None,
    target_pose: Optional[List[float]] = None,
    decimals: int = 1,
) -> str:
    v = _VARIANTS[variant]
    jaw = f"{v['jaw']} {'open' if jaw_open else 'closed'}"
    lines = []
    if valid_actions is not None:
        lines.append(f"{v['last']}: {action_sep.join(valid_actions) if valid_actions else 'none (invalid answer)'}")
    if obs_mode == "offset":
        lines.append(
            f"{v['offset']}: {v['position']} ({_fmt(offset[:3], decimals)}) mm, "
            f"{v['orientation']} ({_fmt(offset[3:6], decimals)}) deg, {jaw}"
        )
    else:
        lines.append(
            f"{v['gripper']}: {v['position']} ({_fmt(gripper_pose[:3], decimals)}) mm, "
            f"{v['orientation']} ({_fmt(gripper_pose[3:6], decimals)}) deg, {jaw}"
        )
        lines.append(
            f"{v['target']}: {v['position']} ({_fmt(target_pose[:3], decimals)}) mm, "
            f"{v['orientation']} ({_fmt(target_pose[3:6], decimals)}) deg"
        )
    if expert_hint:
        lines.append(f"Expert hint: {expert_hint}")
    return "\n".join(lines)


def get_format_instruction(format_name: str, max_actions_per_step: int, action_sep: str) -> str:
    if format_name not in _FORMAT_INSTRUCTIONS:
        raise ValueError(f"Unknown format {format_name!r}. Available: {sorted(_FORMAT_INSTRUCTIONS)}")
    action_example = f"action1{action_sep} action2{action_sep} ..."
    return (
        f"You can take up to {max_actions_per_step} action(s) at a time, separated by '{action_sep}'.\n"
        + _FORMAT_INSTRUCTIONS[format_name].format(action_example=action_example)
    )


def system_prompt(
    format_name: str,
    max_actions_per_step: int,
    action_sep: str,
    max_move_mm: float,
    max_rotate_deg: float,
    trans_tol_mm: float,
    angle_tol_deg: float,
    needs_jaw_close: bool,
    extra_instructions: str = "",
) -> str:
    desc = _ROBOT_DESCRIPTION.format(
        max_move_mm=max_move_mm,
        max_rotate_deg=max_rotate_deg,
        trans_tol_mm=trans_tol_mm,
        angle_tol_deg=angle_tol_deg,
        jaw_hint=" with the jaw closed" if needs_jaw_close else "",
    )
    text = desc + "\n\n" + get_format_instruction(format_name, max_actions_per_step, action_sep)
    if extra_instructions:
        text += "\n\n" + extra_instructions
    return text


def _fmt_pose(pose_mm_deg: List[float]) -> str:
    x, y, z, r, p, yw = pose_mm_deg[:6]
    return f"position ({x:.1f}, {y:.1f}, {z:.1f}) mm, orientation ({r:.1f}, {p:.1f}, {yw:.1f}) deg"


def observation_text(
    init: bool,
    image_placeholder: Optional[str],
    instruction: str,
    active_arm: str,
    gripper_pose: List[float],
    jaw: float,
    target_pose: Optional[List[float]],
    steps_left: int,
    valid_actions: Optional[List[str]] = None,
    format_prompt: str = "",
) -> str:
    lines = []
    if init:
        lines.append("[Initial Observation]:")
    else:
        lines.append(f"After your answer, the extracted valid action(s) is {valid_actions or []}.")
        lines.append("After that, the observation is:")
    if image_placeholder:
        lines.append(image_placeholder)
    lines.append(f"Task: {instruction}")
    lines.append(f"Active arm: {active_arm}")
    lines.append(f"Gripper pose: {_fmt_pose(gripper_pose)}, jaw {jaw:.2f}")
    if target_pose is not None:
        lines.append(f"Target pose:  {_fmt_pose(target_pose)}")
    lines.append(f"Remaining low-level step budget: {steps_left}")
    lines.append("Decide your next action(s).")
    text = "\n".join(lines)
    if format_prompt:
        text += "\n" + format_prompt
    return text
