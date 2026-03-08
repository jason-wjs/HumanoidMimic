"""Termination terms for HumanoidMimic.

这一层只做“是否终止”的判定，不做 reward，也不做 reset。
设计原则和 rewards.py / observations.py 一致：

1. DeepMimic / AMP / ASE：主要看 root 高度、姿态、motion clip 是否结束
2. BeyondMimic：主要看 anchor / body tracking 是否已经严重偏离
3. 函数尽量薄，只消费 articulation 当前状态和 command cache
4. `MotionRefCommand.record_episode_end(...)` 的调用放到之后的 events / env glue，
   这里先把 early termination mask 计算好
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from utils.quat_math import quat_to_heading, wrap_to_pi

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRLEnv


# ===========================================================================
# helpers
# ===========================================================================


def _get_deepmimic_cmd(env: "ManagerBasedRLEnv"):
    from envs.mdp.commands import DeepMimicRefCommand
    return env.command_manager.get_term("motion_ref")   # type: DeepMimicRefCommand



def _get_beyondmimic_cmd(env: "ManagerBasedRLEnv"):
    from envs.mdp.commands import MotionRefCommand
    return env.command_manager.get_term("motion_ref")   # type: MotionRefCommand



def _quat_error_angle(q0: Tensor, q1: Tensor) -> Tensor:
    from utils.quat_math import quat_conjugate, quat_mul

    delta = quat_mul(quat_conjugate(q0), q1)
    imag_norm = torch.linalg.vector_norm(delta[..., 1:], dim=-1)
    real_abs = delta[..., 0].abs().clamp(min=1e-8)
    return 2.0 * torch.atan2(imag_norm, real_abs)



def _select_body_indices(num_bodies: int, body_indices: tuple[int, ...] | None) -> list[int] | slice:
    if body_indices is None:
        return slice(None)
    valid = [i for i in body_indices if 0 <= i < num_bodies]
    return valid if len(valid) > 0 else slice(None)


# ===========================================================================
# A. shared safety terminations
# ===========================================================================


@dataclass
class RootHeightTerminationCfg:
    """根体高度过低终止。"""
    min_height: float = field(default=0.45)



def root_too_low(env: "ManagerBasedRLEnv", cfg: RootHeightTerminationCfg) -> Tensor:
    """当 root 高度低于阈值时终止。"""
    return env.articulation.root_pos_w[:, 2] < cfg.min_height


@dataclass
class RootTiltTerminationCfg:
    """根体倾斜过大终止。"""
    max_tilt_rad: float = field(default=1.05)  # ~60 deg



def root_tilted(env: "ManagerBasedRLEnv", cfg: RootTiltTerminationCfg) -> Tensor:
    """通过重力方向与机体 z 轴夹角近似判定是否摔倒。"""
    root_quat = env.articulation.root_quat_w
    up_vec_b = torch.zeros(env.num_envs, 3, device=env.device)
    up_vec_b[:, 2] = 1.0

    from utils.quat_math import quat_conjugate, quat_rotate_vec

    root_conj = quat_conjugate(root_quat)
    world_up_in_body = quat_rotate_vec(root_conj, up_vec_b)
    cos_tilt = world_up_in_body[:, 2].clamp(-1.0, 1.0)
    tilt = torch.acos(cos_tilt)
    return tilt > cfg.max_tilt_rad


@dataclass
class RootHeadingTerminationCfg:
    """根体相对参考朝向偏差过大终止。"""
    max_heading_error_rad: float = field(default=1.57)  # 90 deg



def bad_root_heading(env: "ManagerBasedRLEnv", cfg: RootHeadingTerminationCfg) -> Tensor:
    cmd = _get_deepmimic_cmd(env)
    ref_frame = cmd.get_ref_frame()

    robot_yaw = quat_to_heading(env.articulation.root_quat_w)
    ref_yaw = quat_to_heading(ref_frame.root_rot)
    return wrap_to_pi(robot_yaw - ref_yaw).abs() > cfg.max_heading_error_rad


# ===========================================================================
# B. DeepMimic / AMP / ASE terminations
# ===========================================================================


@dataclass
class MotionClipEndCfg:
    """motion clip 走到末尾时终止（主要给 clamp clip 用）。"""
    include_wrap_motions: bool = field(default=False)
    eps: float = field(default=1e-4)



def motion_clip_ended(env: "ManagerBasedRLEnv", cfg: MotionClipEndCfg) -> Tensor:
    cmd = _get_deepmimic_cmd(env)
    lib = cmd._motion_lib
    lengths = lib.get_motion_length(cmd.motion_ids)
    loop_modes = lib.get_motion_loop_mode(cmd.motion_ids)

    ended = cmd.motion_phase >= (lengths - cfg.eps)
    if not cfg.include_wrap_motions:
        ended = ended & (loop_modes != 0)
    return ended


# ===========================================================================
# C. BeyondMimic tracking terminations
# ===========================================================================


@dataclass
class AnchorPosTerminationCfg:
    """anchor 位置偏差过大终止。"""
    max_error: float = field(default=0.35)
    z_only: bool = field(default=False)



def bad_anchor_pos(env: "ManagerBasedRLEnv", cfg: AnchorPosTerminationCfg) -> Tensor:
    cmd = _get_beyondmimic_cmd(env)
    if cfg.z_only:
        err = (cmd.ref_anchor_pos_w[:, 2] - cmd.robot_anchor_pos_w[:, 2]).abs()
    else:
        err = torch.linalg.vector_norm(cmd.ref_anchor_pos_w - cmd.robot_anchor_pos_w, dim=-1)
    return err > cfg.max_error


@dataclass
class AnchorRotTerminationCfg:
    """anchor 姿态偏差过大终止。"""
    max_error_rad: float = field(default=1.05)



def bad_anchor_rot(env: "ManagerBasedRLEnv", cfg: AnchorRotTerminationCfg) -> Tensor:
    cmd = _get_beyondmimic_cmd(env)
    err = _quat_error_angle(cmd.ref_anchor_quat_w, cmd.robot_anchor_quat_w)
    return err > cfg.max_error_rad


@dataclass
class BodyPosTerminationCfg:
    """任意关键 body 相对 anchor 的位置偏差过大终止。"""
    max_error: float = field(default=0.45)
    z_only: bool = field(default=False)
    body_indices: tuple[int, ...] | None = field(default=None)



def bad_body_pos(env: "ManagerBasedRLEnv", cfg: BodyPosTerminationCfg) -> Tensor:
    cmd = _get_beyondmimic_cmd(env)
    indices = _select_body_indices(cmd.ref_body_pos_rel.shape[1], cfg.body_indices)

    ref = cmd.ref_body_pos_rel[:, indices]
    robot = cmd.robot_body_pos_rel[:, indices]

    if cfg.z_only:
        err = (ref[..., 2] - robot[..., 2]).abs()
    else:
        err = torch.linalg.vector_norm(ref - robot, dim=-1)
    return torch.any(err > cfg.max_error, dim=-1)


@dataclass
class BodyRotTerminationCfg:
    """任意关键 body 相对 anchor 的朝向偏差过大终止。"""
    max_error_rad: float = field(default=1.2)
    body_indices: tuple[int, ...] | None = field(default=None)



def bad_body_rot(env: "ManagerBasedRLEnv", cfg: BodyRotTerminationCfg) -> Tensor:
    cmd = _get_beyondmimic_cmd(env)
    indices = _select_body_indices(cmd.ref_body_quat_rel.shape[1], cfg.body_indices)

    ref = cmd.ref_body_quat_rel[:, indices]
    robot = cmd.robot_body_quat_rel[:, indices]
    err = _quat_error_angle(ref, robot)
    return torch.any(err > cfg.max_error_rad, dim=-1)


@dataclass
class TrackingFailureTerminationCfg:
    """组合式 BeyondMimic early termination。"""
    anchor_pos_max_error: float = field(default=0.5)
    anchor_rot_max_error_rad: float = field(default=1.2)
    body_pos_max_error: float = field(default=0.6)
    body_rot_max_error_rad: float = field(default=1.4)
    body_indices: tuple[int, ...] | None = field(default=None)



def tracking_failed(env: "ManagerBasedRLEnv", cfg: TrackingFailureTerminationCfg) -> Tensor:
    """把 anchor/body 误差组合成一个 early termination mask。"""
    anchor_pos_fail = bad_anchor_pos(
        env,
        AnchorPosTerminationCfg(max_error=cfg.anchor_pos_max_error),
    )
    anchor_rot_fail = bad_anchor_rot(
        env,
        AnchorRotTerminationCfg(max_error_rad=cfg.anchor_rot_max_error_rad),
    )
    body_pos_fail = bad_body_pos(
        env,
        BodyPosTerminationCfg(max_error=cfg.body_pos_max_error, body_indices=cfg.body_indices),
    )
    body_rot_fail = bad_body_rot(
        env,
        BodyRotTerminationCfg(max_error_rad=cfg.body_rot_max_error_rad, body_indices=cfg.body_indices),
    )
    return anchor_pos_fail | anchor_rot_fail | body_pos_fail | body_rot_fail


__all__ = [
    "RootHeightTerminationCfg", "root_too_low",
    "RootTiltTerminationCfg", "root_tilted",
    "RootHeadingTerminationCfg", "bad_root_heading",
    "MotionClipEndCfg", "motion_clip_ended",
    "AnchorPosTerminationCfg", "bad_anchor_pos",
    "AnchorRotTerminationCfg", "bad_anchor_rot",
    "BodyPosTerminationCfg", "bad_body_pos",
    "BodyRotTerminationCfg", "bad_body_rot",
    "TrackingFailureTerminationCfg", "tracking_failed",
]
