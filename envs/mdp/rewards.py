"""Motion imitation reward terms for HumanoidMimic.

奖励函数分三组，对应不同算法：

  A. DeepMimic 追踪奖励（MimicKit 对齐版）
      track_pose         — 关节姿态误差（当前先用 joint_pos 近似，后续可接 joint_rot）
      track_vel          — 关节速度误差
      track_root_pose    — 根体位置 + 姿态误差
      track_root_vel     — 根体线速度 + 角速度误差
      track_key_body_pos — 关键刚体位置误差

  B. BeyondMimic 追踪奖励（刚体空间，tracking 对齐版）
      track_anchor_pos   — anchor 全局位置误差
      track_anchor_rot   — anchor 全局朝向误差
      track_body_pos     — 全身刚体位置误差（相对 anchor）
      track_body_rot     — 全身刚体朝向误差（相对 anchor）
      track_body_lin_vel — 全身刚体线速度误差（世界坐标）
      track_body_ang_vel — 全身刚体角速度误差（世界坐标）

  C. 共享任务奖励（AMP / ASE / 所有算法通用）
     alive              — 存活奖励（固定常数）
     root_height        — 根体高度保持
     root_heading       — 根体水平朝向保持

mjlab 奖励函数约定
------------------
- 签名：func(env, cfg) -> Tensor[N]
- 返回值：[N] float32，范围通常在 [0, 1]（指数形）或 R（线性形）
- cfg 参数通过 RewardTermCfg.params 传入

奖励函数如何读取参考帧
----------------------
DeepMimic 用 DeepMimicRefCommand，BeyondMimic 用 MotionRefCommand，
两者都注册在 env.command_manager 中。
本文件通过辅助函数 _get_deepmimic_cmd / _get_beyondmimic_cmd 获取。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from utils.quat_math import quat_conjugate, quat_mul, quat_to_heading, wrap_to_pi

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRLEnv


# ===========================================================================
# 辅助：从 env.command_manager 中取 command term
# ===========================================================================

def _get_deepmimic_cmd(env: "ManagerBasedRLEnv"):
    """取 DeepMimicRefCommand 实例（按名称 "motion_ref" 查找）。"""
    from envs.mdp.commands import DeepMimicRefCommand
    return env.command_manager.get_term("motion_ref")   # type: DeepMimicRefCommand


def _get_beyondmimic_cmd(env: "ManagerBasedRLEnv"):
    """取 MotionRefCommand 实例。"""
    from envs.mdp.commands import MotionRefCommand
    return env.command_manager.get_term("motion_ref")   # type: MotionRefCommand


# ===========================================================================
# A. DeepMimic 追踪奖励（关节空间）
# ===========================================================================
#
# MimicKit 的 DeepMimic reward 实际是 5 项：
#   pose / vel / root_pose / root_vel / key_pos
#
# 这里维持同样的结构，让 env_cfg 可以直接按 MimicKit 风格配权重。
# 说明：当前工程里尚未建立 joint_rot / key_body 索引的完整 FK 管线，
# 所以 `track_pose` 先用 joint_pos 近似，`track_key_body_pos` 默认对全 body 做子集选择。


@dataclass
class TrackPoseCfg:
    """关节姿态追踪奖励配置。"""
    exp_scale: float = field(default=10.0)


def track_pose(env: "ManagerBasedRLEnv", cfg: TrackPoseCfg) -> Tensor:
    """关节姿态追踪奖励。

    当前版本用 `joint_pos` 近似 MimicKit 的 `joint_rot` tracking，
    保持 reward 结构对齐，后续若 observation/FK 管线补齐可无缝替换。
    """
    cmd = _get_deepmimic_cmd(env)
    ref_frame = cmd.get_ref_frame()

    diff = env.articulation.joint_pos - ref_frame.joint_pos
    sq_err = (diff ** 2).sum(dim=-1)
    return torch.exp(-cfg.exp_scale * sq_err)


@dataclass
class TrackVelCfg:
    """关节速度追踪奖励的配置。"""
    exp_scale: float = field(default=0.1)


def track_vel(env: "ManagerBasedRLEnv", cfg: TrackVelCfg) -> Tensor:
    """关节速度追踪奖励：r = exp(-scale · ||q̇ - q̂̇||²)。"""
    cmd = _get_deepmimic_cmd(env)
    ref_frame = cmd.get_ref_frame()

    robot_joint_vel = env.articulation.joint_vel        # [N, D]
    ref_joint_vel   = ref_frame.joint_vel               # [N, D]

    sq_err = ((robot_joint_vel - ref_joint_vel) ** 2).sum(dim=-1)   # [N]
    return torch.exp(-cfg.exp_scale * sq_err)


@dataclass
class TrackRootPoseCfg:
    """根体位置 + 朝向追踪奖励的配置。"""
    exp_scale: float = field(default=10.0)
    track_root_xy: bool = field(default=False)
    track_root_z: bool = field(default=True)
    rot_weight: float = field(default=0.1)


def track_root_pose(env: "ManagerBasedRLEnv", cfg: TrackRootPoseCfg) -> Tensor:
    """根体位置 + 朝向追踪，结构对齐 MimicKit 的 `root_pose_r`。"""
    cmd = _get_deepmimic_cmd(env)
    ref_frame = cmd.get_ref_frame()

    robot_root_pos = env.articulation.root_pos_w
    ref_root_pos = ref_frame.root_pos

    pos_diff = ref_root_pos - robot_root_pos
    if not cfg.track_root_xy:
        pos_diff = pos_diff.clone()
        pos_diff[:, :2] = 0.0
    if not cfg.track_root_z:
        pos_diff = pos_diff.clone()
        pos_diff[:, 2] = 0.0

    pos_err = (pos_diff ** 2).sum(dim=-1)

    robot_yaw = quat_to_heading(env.articulation.root_quat_w)
    ref_yaw = quat_to_heading(ref_frame.root_rot)
    rot_err = wrap_to_pi(robot_yaw - ref_yaw) ** 2

    return torch.exp(-cfg.exp_scale * (pos_err + cfg.rot_weight * rot_err))


@dataclass
class TrackRootVelCfg:
    """根体线速度 + 角速度追踪奖励的配置。"""
    exp_scale: float = field(default=2.0)
    ang_vel_weight: float = field(default=0.1)


def track_root_vel(env: "ManagerBasedRLEnv", cfg: TrackRootVelCfg) -> Tensor:
    """根体线速度 + 角速度追踪，结构对齐 MimicKit 的 `root_vel_r`。"""
    cmd = _get_deepmimic_cmd(env)
    ref_frame = cmd.get_ref_frame()

    robot_vel = env.articulation.root_lin_vel_w
    ref_vel = ref_frame.root_vel
    lin_err = ((robot_vel - ref_vel) ** 2).sum(dim=-1)

    robot_ang_vel = getattr(env.articulation, "root_ang_vel_w")
    ref_ang_vel = ref_frame.root_ang_vel
    ang_err = ((robot_ang_vel - ref_ang_vel) ** 2).sum(dim=-1)

    return torch.exp(-cfg.exp_scale * (lin_err + cfg.ang_vel_weight * ang_err))


@dataclass
class TrackKeyBodyPosCfg:
    """关键刚体位置追踪奖励配置。"""
    exp_scale: float = field(default=10.0)
    body_indices: tuple[int, ...] | None = field(default=None)


def track_key_body_pos(env: "ManagerBasedRLEnv", cfg: TrackKeyBodyPosCfg) -> Tensor:
    """关键刚体位置追踪。

    当前实现默认允许直接传 body_indices；若为 None，则退化为全 body。
    """
    cmd = _get_deepmimic_cmd(env)
    ref_frame = cmd.get_ref_frame()

    ref_body_pos = ref_frame.body_pos_w
    robot_body_pos = env.articulation.body_pos_w

    if cfg.body_indices is None:
        indices = slice(None)
    else:
        indices = list(cfg.body_indices)

    sq_err = ((robot_body_pos[:, indices] - ref_body_pos[:, indices]) ** 2).sum(dim=-1)
    return torch.exp(-cfg.exp_scale * sq_err.mean(dim=-1))


# ===========================================================================
# B. BeyondMimic 追踪奖励（刚体空间）
# ===========================================================================
#
# BeyondMimic（Luo et al. 2023）把 DeepMimic 的关节空间误差
# 替换为全身刚体误差，更直接地约束末端执行器的空间位置。
#
# 原版 tracking 的组织方式是：
#   command 层已经准备好 ref + robot 的可比较缓存，reward 只做误差计算。
# 因此本文件不再做机器人侧的几何变换。


def _quat_error_squared(q0: Tensor, q1: Tensor) -> Tensor:
    """四元数角距离平方的稳定近似。

    与 tracking 原版的 `quat_error_magnitude(...) ** 2` 语义对齐。
    这里采用：
        delta = q0^{-1} * q1
        angle = 2 * atan2(||imag(delta)||, |real(delta)|)
    返回 angle^2。
    """
    delta = quat_mul(quat_conjugate(q0), q1)                # [..., 4]
    imag_norm = torch.linalg.vector_norm(delta[..., 1:], dim=-1)
    real_abs = delta[..., 0].abs().clamp(min=1e-8)
    angle = 2.0 * torch.atan2(imag_norm, real_abs)
    return angle ** 2


def _select_body_indices(num_bodies: int, body_indices: tuple[int, ...] | None) -> list[int] | slice:
    if body_indices is None:
        return slice(None)
    valid = [i for i in body_indices if 0 <= i < num_bodies]
    return valid if len(valid) > 0 else slice(None)


@dataclass
class TrackAnchorPosCfg:
    """anchor 全局位置追踪奖励配置。"""
    exp_scale: float = field(default=10.0)


def track_anchor_pos(env: "ManagerBasedRLEnv", cfg: TrackAnchorPosCfg) -> Tensor:
    """anchor 全局位置误差：r = exp(-scale · ||p - p̂||²)。"""
    cmd = _get_beyondmimic_cmd(env)
    sq_err = ((cmd.ref_anchor_pos_w - cmd.robot_anchor_pos_w) ** 2).sum(dim=-1)
    return torch.exp(-cfg.exp_scale * sq_err)


@dataclass
class TrackAnchorRotCfg:
    """anchor 全局朝向追踪奖励配置。"""
    exp_scale: float = field(default=10.0)


def track_anchor_rot(env: "ManagerBasedRLEnv", cfg: TrackAnchorRotCfg) -> Tensor:
    """anchor 全局朝向误差：r = exp(-scale · angle(q,q̂)^2)。"""
    cmd = _get_beyondmimic_cmd(env)
    sq_err = _quat_error_squared(cmd.ref_anchor_quat_w, cmd.robot_anchor_quat_w)
    return torch.exp(-cfg.exp_scale * sq_err)


@dataclass
class TrackBodyPosCfg:
    """全身刚体位置追踪奖励的配置（BeyondMimic）。"""
    exp_scale: float = field(default=40.0)
    body_indices: tuple[int, ...] | None = field(default=None)


def track_body_pos(env: "ManagerBasedRLEnv", cfg: TrackBodyPosCfg) -> Tensor:
    """全身刚体位置追踪（Anchor 相对坐标）。"""
    cmd = _get_beyondmimic_cmd(env)
    body_idx = _select_body_indices(cmd.ref_body_pos_rel.shape[1], cfg.body_indices)
    sq_err = ((cmd.robot_body_pos_rel[:, body_idx] - cmd.ref_body_pos_rel[:, body_idx]) ** 2).sum(dim=-1)
    return torch.exp(-cfg.exp_scale * sq_err.mean(dim=-1))


@dataclass
class TrackBodyRotCfg:
    """全身刚体朝向追踪奖励的配置（BeyondMimic）。"""
    exp_scale: float = field(default=10.0)
    body_indices: tuple[int, ...] | None = field(default=None)


def track_body_rot(env: "ManagerBasedRLEnv", cfg: TrackBodyRotCfg) -> Tensor:
    """全身刚体朝向追踪（Anchor 相对四元数）。"""
    cmd = _get_beyondmimic_cmd(env)
    body_idx = _select_body_indices(cmd.ref_body_quat_rel.shape[1], cfg.body_indices)
    sq_err = _quat_error_squared(cmd.ref_body_quat_rel[:, body_idx], cmd.robot_body_quat_rel[:, body_idx])
    return torch.exp(-cfg.exp_scale * sq_err.mean(dim=-1))


@dataclass
class TrackBodyLinVelCfg:
    """全身刚体线速度追踪奖励的配置（BeyondMimic）。

    速度在世界坐标下比较（BeyondMimic 原文设计）。
    """
    exp_scale: float = field(default=2.0)
    body_indices: tuple[int, ...] | None = field(default=None)


def track_body_lin_vel(env: "ManagerBasedRLEnv", cfg: TrackBodyLinVelCfg) -> Tensor:
    """全身刚体线速度追踪：r = exp(-scale · mean_B ||v - v̂||²)。"""
    cmd = _get_beyondmimic_cmd(env)

    body_idx = _select_body_indices(cmd.ref_body_lin_vel_w.shape[1], cfg.body_indices)
    sq_err = ((cmd.robot_body_lin_vel_w[:, body_idx] - cmd.ref_body_lin_vel_w[:, body_idx]) ** 2).sum(dim=-1)
    return torch.exp(-cfg.exp_scale * sq_err.mean(dim=-1))


@dataclass
class TrackBodyAngVelCfg:
    """全身刚体角速度追踪奖励的配置（BeyondMimic）。"""
    exp_scale: float = field(default=0.5)
    body_indices: tuple[int, ...] | None = field(default=None)


def track_body_ang_vel(env: "ManagerBasedRLEnv", cfg: TrackBodyAngVelCfg) -> Tensor:
    """全身刚体角速度追踪：r = exp(-scale · mean_B ||ω - ω̂||²)。"""
    cmd = _get_beyondmimic_cmd(env)

    body_idx = _select_body_indices(cmd.ref_body_ang_vel_w.shape[1], cfg.body_indices)
    sq_err = ((cmd.robot_body_ang_vel_w[:, body_idx] - cmd.ref_body_ang_vel_w[:, body_idx]) ** 2).sum(dim=-1)
    return torch.exp(-cfg.exp_scale * sq_err.mean(dim=-1))


# ===========================================================================
# C. 共享任务奖励（AMP / ASE / 所有算法通用）
# ===========================================================================
#
# AMP 和 ASE 的任务奖励不依赖参考帧——它们的"风格"由判别器隐式提供。
# 这里只需要给出"任务目标"的奖励信号，常见的有：
#   - 存活（不倒）
#   - 根体高度（不要蹲太低）
#   - 根体水平朝向（保持前向）
#
# 这些奖励同样适用于 DeepMimic / BeyondMimic 作为辅助项。


@dataclass
class AliveCfg:
    """存活奖励配置。"""
    #: 每步固定奖励值
    value: float = field(default=1.0)


def alive(env: "ManagerBasedRLEnv", cfg: AliveCfg) -> Tensor:
    """存活奖励：每步固定返回 cfg.value（[N] 全为同一常数）。

    当 termination 触发时 mjlab 会将该步奖励清零，所以这里不需要判断。
    """
    return torch.full(
        (env.num_envs,), cfg.value,
        dtype=torch.float32, device=env.device,
    )


@dataclass
class RootHeightCfg:
    """根体高度保持奖励配置。"""
    #: 目标高度（米），G1 站立约 0.75m
    target_height: float = field(default=0.75)
    exp_scale: float = field(default=20.0)


def root_height(env: "ManagerBasedRLEnv", cfg: RootHeightCfg) -> Tensor:
    """鼓励机器人保持目标站立高度：r = exp(-scale · (z - z_target)²)。"""
    z = env.articulation.root_pos_w[:, 2]                        # [N]
    dz = z - cfg.target_height                                   # [N]
    return torch.exp(-cfg.exp_scale * dz ** 2)


@dataclass
class RootHeadingCfg:
    """根体水平朝向保持奖励配置。

    鼓励机器人保持初始朝向（yaw=0），防止原地打转。
    AMP / ASE 通常不需要此项（由风格约束保证），可选用。
    """
    exp_scale: float = field(default=5.0)


def root_heading(env: "ManagerBasedRLEnv", cfg: RootHeadingCfg) -> Tensor:
    """朝向保持：r = exp(-scale · yaw²)，鼓励 yaw ≈ 0（初始朝向）。"""
    quat = env.articulation.root_quat_w                          # [N, 4]
    yaw  = quat_to_heading(quat)                                 # [N]
    return torch.exp(-cfg.exp_scale * yaw ** 2)


# ===========================================================================
# __all__
# ===========================================================================

__all__ = [
    # A. DeepMimic
    "TrackPoseCfg",       "track_pose",
    "TrackVelCfg",        "track_vel",
    "TrackRootPoseCfg",   "track_root_pose",
    "TrackRootVelCfg",    "track_root_vel",
    "TrackKeyBodyPosCfg", "track_key_body_pos",
    # B. BeyondMimic
    "TrackAnchorPosCfg",  "track_anchor_pos",
    "TrackAnchorRotCfg",  "track_anchor_rot",
    "TrackBodyPosCfg",    "track_body_pos",
    "TrackBodyRotCfg",    "track_body_rot",
    "TrackBodyLinVelCfg", "track_body_lin_vel",
    "TrackBodyAngVelCfg", "track_body_ang_vel",
    # C. 共享
    "AliveCfg",           "alive",
    "RootHeightCfg",      "root_height",
    "RootHeadingCfg",     "root_heading",
]
