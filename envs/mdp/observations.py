"""Observation terms for HumanoidMimic.

本文件先实现 observation 的第一阶段骨架：

A. DeepMimic-style 核心观测
   - robot proprioception（当前机器人状态）
   - reference delta / target features（参考运动相关信息）
   - optional phase encoding

B. BeyondMimic-style 核心观测
   - robot anchor pose / velocity
   - robot body relative pose
   - motion anchor target（相对于 robot anchor）
   - motion body target（直接读取 command cache）

设计原则
--------
1. 只做 observation，不做 reward/termination 逻辑
2. 优先复用 `commands.py` 里已经稳定下来的 caches
3. 输出全部为 `Tensor [N, obs_dim]`
4. 尽量保持“可组合”：env_cfg 之后可挑选这些 term 拼 observation group
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from utils.quat_math import quat_conjugate, quat_mul, quat_rotate_vec

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRLEnv


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _get_deepmimic_cmd(env: "ManagerBasedRLEnv"):
    from envs.mdp.commands import DeepMimicRefCommand
    return env.command_manager.get_term("motion_ref")  # type: DeepMimicRefCommand


def _get_beyondmimic_cmd(env: "ManagerBasedRLEnv"):
    from envs.mdp.commands import MotionRefCommand
    return env.command_manager.get_term("motion_ref")  # type: MotionRefCommand


def _flatten_last_two(x: Tensor) -> Tensor:
    """把 [N, A, B] 压平成 [N, A*B]。"""
    return x.reshape(x.shape[0], -1)


def _quat_to_6d(q: Tensor) -> Tensor:
    """四元数转 6D rotation representation。

    取旋转矩阵前两列，既连续又比直接用 quat 更适合 observation。
    输入:  [N, 4] 或 [N, B, 4]
    输出:  [N, 6] 或 [N, B, 6]
    """
    w, x, y, z = q.unbind(-1)

    m00 = 1 - 2 * (y * y + z * z)
    m01 = 2 * (x * y - z * w)
    m02 = 2 * (x * z + y * w)

    m10 = 2 * (x * y + z * w)
    m11 = 1 - 2 * (x * x + z * z)
    m12 = 2 * (y * z - x * w)

    # 前两列：[c0 | c1] = [[m00,m10,m20], [m01,m11,m21]]
    m20 = 2 * (x * z - y * w)
    m21 = 2 * (y * z + x * w)

    c0 = torch.stack([m00, m10, m20], dim=-1)
    c1 = torch.stack([m01, m11, m21], dim=-1)
    return torch.cat([c0, c1], dim=-1)


def _phase_encoding(phase: Tensor, num_harmonics: int) -> Tensor:
    """phase -> [phase, sin(2πk phase), cos(2πk phase)]。"""
    phase = phase.unsqueeze(-1)  # [N, 1]
    if num_harmonics <= 0:
        return phase

    k = torch.arange(1, num_harmonics + 1, device=phase.device, dtype=phase.dtype)  # [H]
    angle = 2.0 * torch.pi * phase * k.unsqueeze(0)                                   # [N, H]
    return torch.cat([phase, torch.sin(angle), torch.cos(angle)], dim=-1)


# ---------------------------------------------------------------------------
# A. DeepMimic-style observations
# ---------------------------------------------------------------------------

@dataclass
class PhaseObsCfg:
    """相位编码配置。"""
    num_harmonics: int = field(default=0)


def phase_obs(env: "ManagerBasedRLEnv", cfg: PhaseObsCfg) -> Tensor:
    """当前参考 motion phase 的显式编码。

    输入来自 `DeepMimicRefCommand.motion_phase`。
    为了得到归一化 phase，需要除以当前 clip duration。
    """
    cmd = _get_deepmimic_cmd(env)
    lengths = cmd._motion_lib.get_motion_length(cmd.motion_ids).clamp(min=1e-6)  # [N]
    phase = (cmd.motion_phase / lengths).clamp(0.0, 1.0)                          # [N]
    return _phase_encoding(phase, cfg.num_harmonics)


@dataclass
class RobotProprioObsCfg:
    """机器人本体观测配置。"""
    include_root_height: bool = field(default=True)


def robot_proprio_obs(env: "ManagerBasedRLEnv", cfg: RobotProprioObsCfg) -> Tensor:
    """机器人低层本体观测。

    组成：
      - root height（可选）      [1]
      - root orientation 6D      [6]
      - root linear vel          [3]
      - root angular vel         [3]
      - joint pos                [D]
      - joint vel                [D]
    """
    art = env.articulation

    obs = []
    if cfg.include_root_height:
        obs.append(art.root_pos_w[:, 2:3])

    obs.append(_quat_to_6d(art.root_quat_w))
    obs.append(art.root_lin_vel_w)
    obs.append(art.root_ang_vel_w)
    obs.append(art.joint_pos)
    obs.append(art.joint_vel)

    return torch.cat(obs, dim=-1)


@dataclass
class DeepMimicTargetObsCfg:
    """DeepMimic target/reference 观测配置。"""
    include_root_delta_xy: bool = field(default=False)
    include_key_body_subset: tuple[int, ...] | None = field(default=None)


def deepmimic_target_obs(env: "ManagerBasedRLEnv", cfg: DeepMimicTargetObsCfg) -> Tensor:
    """DeepMimic 风格 target/reference 观测。

    目标：给 policy 一个“当前需要追踪的参考状态”。

    组成：
      - root delta pos（默认只保留 z，也可启用 xy）
      - ref root orientation 6D
      - ref root lin vel / ang vel
      - ref joint pos / joint vel
      - 可选 key body 相对位置
    """
    cmd = _get_deepmimic_cmd(env)
    ref = cmd.get_ref_frame()
    art = env.articulation

    root_delta = ref.root_pos - art.root_pos_w                 # [N, 3]
    if not cfg.include_root_delta_xy:
        root_delta = root_delta.clone()
        root_delta[:, :2] = 0.0

    obs = [
        root_delta,
        _quat_to_6d(ref.root_rot),
        ref.root_vel,
        ref.root_ang_vel,
        ref.joint_pos,
        ref.joint_vel,
    ]

    if cfg.include_key_body_subset is not None:
        body_idx = list(cfg.include_key_body_subset)
        robot_body = art.body_pos_w[:, body_idx]             # [N, K, 3]
        ref_body = ref.body_pos_w[:, body_idx]               # [N, K, 3]
        key_delta = ref_body - robot_body                    # [N, K, 3]
        obs.append(_flatten_last_two(key_delta))

    return torch.cat(obs, dim=-1)


# ---------------------------------------------------------------------------
# B. BeyondMimic-style observations
# ---------------------------------------------------------------------------

@dataclass
class RobotAnchorObsCfg:
    """robot anchor 观测配置。"""
    include_position: bool = field(default=False)


def robot_anchor_obs(env: "ManagerBasedRLEnv", cfg: RobotAnchorObsCfg) -> Tensor:
    """robot anchor 当前状态。

    默认不直接暴露 world position，避免策略过拟合 env origin；
    但保留开关便于 debug / 特殊任务。
    """
    cmd = _get_beyondmimic_cmd(env)

    obs = []
    if cfg.include_position:
        obs.append(cmd.robot_anchor_pos_w)
    obs.append(_quat_to_6d(cmd.robot_anchor_quat_w))
    obs.append(cmd.robot_body_lin_vel_w[:, cmd._anchor_idx, :])
    obs.append(cmd.robot_body_ang_vel_w[:, cmd._anchor_idx, :])
    return torch.cat(obs, dim=-1)


@dataclass
class RobotBodyObsCfg:
    """robot body 相对姿态观测配置。"""
    body_indices: tuple[int, ...] | None = field(default=None)


def robot_body_obs(env: "ManagerBasedRLEnv", cfg: RobotBodyObsCfg) -> Tensor:
    """robot 全身 body 的 anchor-relative pose。

    组成：
      - robot_body_pos_rel   [N, B, 3]
      - robot_body_quat_rel  [N, B, 6]   (6D rotation)
    """
    cmd = _get_beyondmimic_cmd(env)

    if cfg.body_indices is None:
        pos = cmd.robot_body_pos_rel
        quat = cmd.robot_body_quat_rel
    else:
        idx = list(cfg.body_indices)
        pos = cmd.robot_body_pos_rel[:, idx]
        quat = cmd.robot_body_quat_rel[:, idx]

    return torch.cat([
        _flatten_last_two(pos),
        _flatten_last_two(_quat_to_6d(quat)),
    ], dim=-1)


@dataclass
class MotionTargetObsCfg:
    """BeyondMimic target observation 配置。"""
    body_indices: tuple[int, ...] | None = field(default=None)
    include_anchor_target: bool = field(default=True)


def motion_target_obs(env: "ManagerBasedRLEnv", cfg: MotionTargetObsCfg) -> Tensor:
    """BeyondMimic 的目标观测。

    思路和 tracking 类似：
      - 给 policy 当前 robot anchor frame 下的 motion target
      - 直接复用 `MotionRefCommand` 里已经准备好的 caches

    组成：
      - （可选）reference anchor 相对 robot anchor 的 delta
+        position 用 robot anchor frame 表达
+        orientation 用 robot anchor frame 表达
      - reference body relative pose
      - reference body global velocity
    """
    cmd = _get_beyondmimic_cmd(env)

    obs = []

    if cfg.include_anchor_target:
        # 把 ref anchor 表达到 robot anchor 局部坐标系下
        delta_anchor_pos_w = cmd.ref_anchor_pos_w - cmd.robot_anchor_pos_w           # [N, 3]
        robot_anchor_conj = quat_conjugate(cmd.robot_anchor_quat_w)                  # [N, 4]
        anchor_pos_b = quat_rotate_vec(robot_anchor_conj, delta_anchor_pos_w)        # [N, 3]
        anchor_quat_b = quat_mul(robot_anchor_conj, cmd.ref_anchor_quat_w)           # [N, 4]
        obs.extend([anchor_pos_b, _quat_to_6d(anchor_quat_b)])

    if cfg.body_indices is None:
        ref_pos_rel = cmd.ref_body_pos_rel
        ref_quat_rel = cmd.ref_body_quat_rel
        ref_lin_vel = cmd.ref_body_lin_vel_w
        ref_ang_vel = cmd.ref_body_ang_vel_w
    else:
        idx = list(cfg.body_indices)
        ref_pos_rel = cmd.ref_body_pos_rel[:, idx]
        ref_quat_rel = cmd.ref_body_quat_rel[:, idx]
        ref_lin_vel = cmd.ref_body_lin_vel_w[:, idx]
        ref_ang_vel = cmd.ref_body_ang_vel_w[:, idx]

    obs.extend([
        _flatten_last_two(ref_pos_rel),
        _flatten_last_two(_quat_to_6d(ref_quat_rel)),
        _flatten_last_two(ref_lin_vel),
        _flatten_last_two(ref_ang_vel),
    ])

    return torch.cat(obs, dim=-1)


# ---------------------------------------------------------------------------
# shared convenience observation
# ---------------------------------------------------------------------------

@dataclass
class TrackingErrorObsCfg:
    """把 robot/reference 差值直接拼成 observation 的简洁项。"""
    body_indices: tuple[int, ...] | None = field(default=None)


def tracking_error_obs(env: "ManagerBasedRLEnv", cfg: TrackingErrorObsCfg) -> Tensor:
    """直接暴露当前 tracking error 特征给策略。

    不是原版必须项，但在教学和调试阶段非常有帮助。
    """
    cmd = _get_beyondmimic_cmd(env)

    if cfg.body_indices is None:
        pos_err = cmd.ref_body_pos_rel - cmd.robot_body_pos_rel
        quat_err = quat_mul(quat_conjugate(cmd.robot_body_quat_rel), cmd.ref_body_quat_rel)
    else:
        idx = list(cfg.body_indices)
        pos_err = cmd.ref_body_pos_rel[:, idx] - cmd.robot_body_pos_rel[:, idx]
        quat_err = quat_mul(
            quat_conjugate(cmd.robot_body_quat_rel[:, idx]),
            cmd.ref_body_quat_rel[:, idx],
        )

    return torch.cat([
        _flatten_last_two(pos_err),
        _flatten_last_two(_quat_to_6d(quat_err)),
    ], dim=-1)


__all__ = [
    # helpers / low-level
    "PhaseObsCfg", "phase_obs",
    "RobotProprioObsCfg", "robot_proprio_obs",
    "DeepMimicTargetObsCfg", "deepmimic_target_obs",
    # beyondmimic
    "RobotAnchorObsCfg", "robot_anchor_obs",
    "RobotBodyObsCfg", "robot_body_obs",
    "MotionTargetObsCfg", "motion_target_obs",
    # shared
    "TrackingErrorObsCfg", "tracking_error_obs",
]
