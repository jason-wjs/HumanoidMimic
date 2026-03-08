"""Unitree G1 joint constants for HumanoidMimic.

This file defines the canonical joint ordering used throughout HumanoidMimic.
The order here determines the layout of the ``joint_dof`` slice in every
Motion frame::

    frame = [root_pos(3), root_rot(3), joint_dof(DOF_SIZE)]
                                        ↑
                        joint_dof[i] corresponds to JOINT_NAMES[i]

Why this file exists (and g1_cfg.py does not)
---------------------------------------------
mjlab's ``g1_constants.py`` already covers everything needed to *load and
simulate* G1: XML path, actuator specs, PD gains, keyframes, collision geoms,
and the ``get_g1_robot_cfg()`` factory.  Callers should import those directly.

What mjlab does NOT provide is an *ordered* list of joint names mapping
one-to-one with MoCap DOF indices.  Its actuator configs use regex patterns
(``".*_hip_pitch_joint"``), which deliberately avoid a fixed ordering.

This file fills that single gap.  It is the interface contract between
``motions/`` (MoCap data layer) and ``envs/`` (simulation layer):

  MoCap retargeting writes motion.pkl with dof[i] = angle of JOINT_NAMES[i].
  envs/ reads mjlab's qpos in the same order → direct element-wise comparison.

MuJoCo assigns DOF indices in depth-first XML traversal order.
The ordering below matches ``mjlab/.../unitree_g1/xmls/g1.xml``.

Joint groups
------------
Left leg  (6 DOF):  indices  0 –  5
Right leg (6 DOF):  indices  6 – 11
Waist     (3 DOF):  indices 12 – 14
Left arm  (7 DOF):  indices 15 – 21
Right arm (7 DOF):  indices 22 – 28
                            ───────
Total controlled DOF:         29

Note: the G1 without hands has 29 controlled joints.  The version *with*
hands (g1_with_hands.xml) adds finger joints and would have more DOFs.
This file targets the standard G1 (no hands).
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Ordered joint name list
# Matches depth-first XML traversal order (= MuJoCo qpos order).
# ---------------------------------------------------------------------------

JOINT_NAMES: tuple[str, ...] = (
    # ── Left leg ────────────────────────────────────────── idx 0-5
    "left_hip_pitch_joint",    # 0
    "left_hip_roll_joint",     # 1
    "left_hip_yaw_joint",      # 2
    "left_knee_joint",         # 3
    "left_ankle_pitch_joint",  # 4
    "left_ankle_roll_joint",   # 5
    # ── Right leg ───────────────────────────────────────── idx 6-11
    "right_hip_pitch_joint",   # 6
    "right_hip_roll_joint",    # 7
    "right_hip_yaw_joint",     # 8
    "right_knee_joint",        # 9
    "right_ankle_pitch_joint", # 10
    "right_ankle_roll_joint",  # 11
    # ── Waist ───────────────────────────────────────────── idx 12-14
    "waist_yaw_joint",         # 12
    "waist_roll_joint",        # 13
    "waist_pitch_joint",       # 14
    # ── Left arm ────────────────────────────────────────── idx 15-21
    "left_shoulder_pitch_joint",  # 15
    "left_shoulder_roll_joint",   # 16
    "left_shoulder_yaw_joint",    # 17
    "left_elbow_joint",           # 18
    "left_wrist_roll_joint",      # 19
    "left_wrist_pitch_joint",     # 20
    "left_wrist_yaw_joint",       # 21
    # ── Right arm ───────────────────────────────────────── idx 22-28
    "right_shoulder_pitch_joint", # 22
    "right_shoulder_roll_joint",  # 23
    "right_shoulder_yaw_joint",   # 24
    "right_elbow_joint",          # 25
    "right_wrist_roll_joint",     # 26
    "right_wrist_pitch_joint",    # 27
    "right_wrist_yaw_joint",      # 28
)

DOF_SIZE: int = len(JOINT_NAMES)  # 29

# ---------------------------------------------------------------------------
# Convenience index look-up
# ---------------------------------------------------------------------------

#: Map joint name → DOF index (inverse of JOINT_NAMES)
JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(JOINT_NAMES)}

# ---------------------------------------------------------------------------
# Joint group slices  (useful for partial observations / rewards)
# ---------------------------------------------------------------------------

LEFT_LEG_SLICE  = slice(0,  6)   # left  hip × 3, knee, ankle × 2
RIGHT_LEG_SLICE = slice(6,  12)  # right hip × 3, knee, ankle × 2
WAIST_SLICE     = slice(12, 15)  # waist yaw / roll / pitch
LEFT_ARM_SLICE  = slice(15, 22)  # left  shoulder × 3, elbow, wrist × 3
RIGHT_ARM_SLICE = slice(22, 29)  # right shoulder × 3, elbow, wrist × 3

LEG_SLICE  = slice(0,  12)   # both legs combined
ARM_SLICE  = slice(15, 29)   # both arms combined

# ---------------------------------------------------------------------------
# Default standing pose (joint angles in radians)
# Mirrors mjlab's HOME_KEYFRAME for joints in JOINT_NAMES order.
# Used as the fallback pose when resetting episodes.
# ---------------------------------------------------------------------------

import math as _math

DEFAULT_JOINT_POS: tuple[float, ...] = (
    # left leg
    -0.1,   # left_hip_pitch
     0.0,   # left_hip_roll
     0.0,   # left_hip_yaw
     0.3,   # left_knee
    -0.2,   # left_ankle_pitch
     0.0,   # left_ankle_roll
    # right leg
    -0.1,   # right_hip_pitch
     0.0,   # right_hip_roll
     0.0,   # right_hip_yaw
     0.3,   # right_knee
    -0.2,   # right_ankle_pitch
     0.0,   # right_ankle_roll
    # waist
     0.0,   # waist_yaw
     0.0,   # waist_roll
     0.0,   # waist_pitch
    # left arm
     0.2,   # left_shoulder_pitch
     0.2,   # left_shoulder_roll
     0.0,   # left_shoulder_yaw
     1.28,  # left_elbow
     0.0,   # left_wrist_roll
     0.0,   # left_wrist_pitch
     0.0,   # left_wrist_yaw
    # right arm
     0.2,   # right_shoulder_pitch
    -0.2,   # right_shoulder_roll
     0.0,   # right_shoulder_yaw
     1.28,  # right_elbow
     0.0,   # right_wrist_roll
     0.0,   # right_wrist_pitch
     0.0,   # right_wrist_yaw
)

assert len(DEFAULT_JOINT_POS) == DOF_SIZE, (
    f"DEFAULT_JOINT_POS length {len(DEFAULT_JOINT_POS)} != DOF_SIZE {DOF_SIZE}"
)
