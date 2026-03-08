"""AMP / ASE discriminator observation (disc_obs) computation.

Background
----------
The AMP discriminator judges whether a window of motion "looks like" real
MoCap or policy-generated movement.  Its input – disc_obs – is built from
a short history of consecutive kinematic states (default: 2 steps).

Why a window instead of a single frame?
  A single frame only captures pose (joint angles).  A 2-step window also
  encodes how the pose *changed*, giving the discriminator implicit velocity
  information even before the explicit velocity terms are appended.

Why a local coordinate frame?
  MoCap clips have the character walking forward indefinitely; the absolute
  root position keeps growing.  Converting to a frame anchored at the current
  root heading makes the representation translation-invariant: "walking at
  x=0" and "walking at x=100" become identical observations.  Only the
  *heading* rotation is removed (yaw), not the full orientation, so the
  discriminator can still detect whether the robot is leaning forward or
  sideways.

What goes into disc_obs per step?
  For each of the N_steps frames the following is extracted and expressed in
  the *heading-local* frame of the *last* (most recent) step:

    root_h             [1]   – root height (absolute Z, kept in world frame)
    root_pos_local_xy  [2]   – root XY offset from last frame, in heading frame
    root_rot_local     [6]   – root orientation as tan-norm (2 orthonormal cols
                               of the rotation matrix) in local heading frame
    root_vel_local     [3]   – root linear velocity rotated into local frame
    root_ang_vel_local [3]   – root angular velocity rotated into local frame
    joint_pos          [D]   – joint angles (already body-local, no transform)
    joint_vel          [D]   – joint velocities (same)

  Per-step size = 1 + 2 + 6 + 3 + 3 + D + D = 15 + 2*D

  disc_obs = concat of all steps, shape [N, N_steps * (15 + 2*D)]

数据来源（重构后）
------------------
build_disc_obs() 接收 MotionFrame 列表，每个 MotionFrame 来自 MotionLib.calc_motion_frame()
或 mjlab env 当前状态的封装。MotionFrame 中的 root_* 字段由 motion_lib 直接从
body_pos_w[:, 0] / body_quat_w[:, 0] 提取，无需额外转换。

Coordinate conventions
-----------------------
* Quaternions throughout: (w, x, y, z)
* heading = yaw component of the root quaternion; "heading frame" means the
  world frame rotated so that +X points in the direction the root is facing
  (ignoring pitch/roll).
* tan-norm encoding: given a rotation R, we store the first two columns of R
  as a 6-vector [R[:,0], R[:,1]].  This is continuous and avoids the
  double-cover issue of quaternions.

Public API
----------
    disc_obs = build_disc_obs(frames)

where ``frames`` is a list of ``MotionFrame`` namedtuples (length N_steps),
oldest first, each with tensors of shape [N, ...].
"""

from __future__ import annotations

from typing import Sequence

import torch

from motions.motion_lib import MotionFrame


# ---------------------------------------------------------------------------
# Rotation helpers (local to this module – no external dependency)
# ---------------------------------------------------------------------------

def _quat_mul(q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    """Hamilton product q0 * q1  (w, x, y, z)."""
    w0, x0, y0, z0 = q0.unbind(-1)
    w1, x1, y1, z1 = q1.unbind(-1)
    return torch.stack([
        w0*w1 - x0*x1 - y0*y1 - z0*z1,
        w0*x1 + x0*w1 + y0*z1 - z0*y1,
        w0*y1 - x0*z1 + y0*w1 + z0*x1,
        w0*z1 + x0*y1 - y0*x1 + z0*w1,
    ], dim=-1)


def _quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0])


def _quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3-D vector v by unit quaternion q  (w, x, y, z).

    Args:
        q: [..., 4]
        v: [..., 3]
    Returns:
        [..., 3]
    """
    v_q = torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1)
    rotated = _quat_mul(_quat_mul(q, v_q), _quat_conjugate(q))
    return rotated[..., 1:]


def _calc_heading_quat_inv(q: torch.Tensor) -> torch.Tensor:
    """Return the inverse of the *heading* (yaw) quaternion extracted from q.

    Args:
        q: [..., 4]  root quaternion (w, x, y, z)
    Returns:
        [..., 4]  heading-inverse quaternion
    """
    fwd = _quat_rotate(q, q.new_tensor([1.0, 0.0, 0.0]).expand_as(q[..., :3]))
    yaw = torch.atan2(fwd[..., 1], fwd[..., 0])
    half = yaw * 0.5
    w = torch.cos(half)
    z = torch.sin(half)
    heading_q = torch.stack([
        w,
        torch.zeros_like(w),
        torch.zeros_like(w),
        z,
    ], dim=-1)
    return _quat_conjugate(heading_q)


def _quat_to_tan_norm(q: torch.Tensor) -> torch.Tensor:
    """Encode a quaternion as the first two columns of its rotation matrix.

    Args:
        q: [..., 4]  (w, x, y, z)
    Returns:
        [..., 6]
    """
    w, x, y, z = q.unbind(-1)
    c0 = torch.stack([
        1 - 2*(y*y + z*z),
        2*(x*y + w*z),
        2*(x*z - w*y),
    ], dim=-1)
    c1 = torch.stack([
        2*(x*y - w*z),
        1 - 2*(x*x + z*z),
        2*(y*z + w*x),
    ], dim=-1)
    return torch.cat([c0, c1], dim=-1)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_disc_obs(
    frames: Sequence[MotionFrame],
) -> torch.Tensor:
    """Build the discriminator observation from a window of motion frames.

    Parameters
    ----------
    frames:
        A sequence of ``MotionFrame`` namedtuples, **oldest first**.
        All tensors inside each frame must have shape ``[N, ...]`` and live on
        the same device.  Minimum length: 1 (though 2 is the typical default).

    Returns
    -------
    torch.Tensor
        Shape ``[N, N_steps * per_step_dim]`` where
        ``per_step_dim = 15 + 2 * dof_size``.

    Notes
    -----
    The *reference frame* is anchored at the **last** (most recent) step:
      - Translation origin  = last frame's root_pos (XY only; Z kept absolute)
      - Rotation reference  = last frame's heading (yaw of root_rot)

    MotionFrame.root_* fields are already extracted from body_pos_w[:, 0] /
    body_quat_w[:, 0] by MotionLib.calc_motion_frame() — no extra conversion
    needed here.
    """
    assert len(frames) >= 1, "Need at least one frame"

    last = frames[-1]
    heading_inv_rot = _calc_heading_quat_inv(last.root_rot)   # [N, 4]

    per_step_obs: list[torch.Tensor] = []

    for frame in frames:
        # ---- root height (absolute Z) ----
        root_h = frame.root_pos[:, 2:3]                       # [N, 1]

        # ---- root XY position in heading frame ----
        # 使用加法而非 in-place 修改，避免污染 MotionFrame 中的共享张量
        delta_xy = frame.root_pos[:, :2] - last.root_pos[:, :2]   # [N, 2]
        delta_3d = torch.cat([delta_xy, torch.zeros_like(root_h)], dim=-1)  # [N, 3]
        root_pos_local = _quat_rotate(heading_inv_rot, delta_3d)[:, :2]     # [N, 2]

        # ---- root orientation in heading frame (tan-norm) ----
        root_rot_local = _quat_mul(heading_inv_rot, frame.root_rot)  # [N, 4]
        root_rot_obs   = _quat_to_tan_norm(root_rot_local)           # [N, 6]

        # ---- velocities in heading frame ----
        root_vel_local     = _quat_rotate(heading_inv_rot, frame.root_vel)      # [N, 3]
        root_ang_vel_local = _quat_rotate(heading_inv_rot, frame.root_ang_vel)  # [N, 3]

        # ---- joint quantities (body-local, no transform needed) ----
        joint_pos = frame.joint_pos   # [N, D]
        joint_vel = frame.joint_vel   # [N, D]

        # dims: 1 + 2 + 6 + 3 + 3 + D + D = 15 + 2*D
        step_obs = torch.cat([
            root_h,
            root_pos_local,
            root_rot_obs,
            root_vel_local,
            root_ang_vel_local,
            joint_pos,
            joint_vel,
        ], dim=-1)

        per_step_obs.append(step_obs)

    return torch.cat(per_step_obs, dim=-1)


def disc_obs_dim(dof_size: int, num_steps: int = 2) -> int:
    """Return the total size of the disc_obs vector.

    Parameters
    ----------
    dof_size:  number of controllable joint DOFs (29 for G1)
    num_steps: number of consecutive frames in the observation window

    Per-step breakdown:
        root_h(1) + root_pos_xy(2) + tan_norm(6)
        + root_vel(3) + root_ang_vel(3) + joint_pos(D) + joint_vel(D)
        = 15 + 2*D
    """
    per_step = 15 + 2 * dof_size
    return per_step * num_steps
