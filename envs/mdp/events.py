"""Reset / bookkeeping events for HumanoidMimic.

这层负责两件事：

1. reset 时把机器人初始化到参考 motion 对应姿态附近
2. episode 结束时，把 early termination 信号回传给 command 层

设计上保持“薄事件层”：
- command 负责准备参考帧与 reset noise
- event 负责把这些状态真正写入 simulation
- termination 负责产生 fail mask
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from utils.quat_math import quat_mul

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


# ===========================================================================
# helpers
# ===========================================================================


def _all_env_ids(env: "ManagerBasedRlEnv") -> Tensor:
    return torch.arange(env.num_envs, device=env.device, dtype=torch.long)



def _get_deepmimic_cmd(env: "ManagerBasedRlEnv"):
    from envs.mdp.commands import DeepMimicRefCommand
    return env.command_manager.get_term("motion_ref")   # type: DeepMimicRefCommand



def _get_beyondmimic_cmd(env: "ManagerBasedRlEnv"):
    from envs.mdp.commands import MotionRefCommand
    return env.command_manager.get_term("motion_ref")   # type: MotionRefCommand


# ===========================================================================
# A. DeepMimic-style reset
# ===========================================================================


@dataclass
class ResetToDeepMimicRefCfg:
    """把机器人重置到当前 DeepMimic 参考帧。"""
    zero_root_velocity: bool = field(default=True)
    zero_joint_velocity: bool = field(default=True)
    add_env_origin: bool = field(default=True)



def reset_to_deepmimic_ref(env: "ManagerBasedRlEnv", env_ids: Tensor | None, cfg: ResetToDeepMimicRefCfg) -> None:
    """将指定 env 直接重置到 `DeepMimicRefCommand.ref_frame`。"""
    if env_ids is None:
        env_ids = _all_env_ids(env)
    if len(env_ids) == 0:
        return

    cmd = _get_deepmimic_cmd(env)
    ref = cmd.get_ref_frame()
    robot = env.articulation

    root_pos = ref.root_pos[env_ids].clone()
    if cfg.add_env_origin and hasattr(env, "scene") and hasattr(env.scene, "env_origins"):
        root_pos = root_pos + env.scene.env_origins[env_ids]

    root_quat = ref.root_rot[env_ids].clone()
    root_lin_vel = torch.zeros_like(ref.root_vel[env_ids]) if cfg.zero_root_velocity else ref.root_vel[env_ids].clone()
    root_ang_vel = (
        torch.zeros_like(ref.root_ang_vel[env_ids])
        if cfg.zero_root_velocity
        else ref.root_ang_vel[env_ids].clone()
    )
    root_state = torch.cat([root_pos, root_quat, root_lin_vel, root_ang_vel], dim=-1)

    joint_pos = ref.joint_pos[env_ids].clone()
    joint_vel = torch.zeros_like(ref.joint_vel[env_ids]) if cfg.zero_joint_velocity else ref.joint_vel[env_ids].clone()

    robot.write_root_state_to_sim(root_state, env_ids=env_ids)
    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)


# ===========================================================================
# B. BeyondMimic-style reset
# ===========================================================================


@dataclass
class ResetToMotionRefCfg:
    """把机器人重置到当前 motion reference，并应用 command 采样出的 init noise。"""
    zero_root_velocity: bool = field(default=True)
    zero_joint_velocity: bool = field(default=True)
    add_env_origin: bool = field(default=True)
    consume_noise_flag: bool = field(default=True)



def reset_to_motion_ref(env: "ManagerBasedRlEnv", env_ids: Tensor | None, cfg: ResetToMotionRefCfg) -> None:
    """将机器人 reset 到 `MotionRefCommand` 当前参考帧附近。"""
    if env_ids is None:
        env_ids = _all_env_ids(env)
    if len(env_ids) == 0:
        return

    cmd = _get_beyondmimic_cmd(env)
    ref = cmd.get_ref_frame()

    robot = env.articulation

    root_pos = ref.root_pos[env_ids].clone() + cmd.init_root_pos_delta[env_ids]
    if cfg.add_env_origin and hasattr(env, "scene") and hasattr(env.scene, "env_origins"):
        root_pos = root_pos + env.scene.env_origins[env_ids]

    root_quat = quat_mul(cmd.init_root_rot_delta[env_ids], ref.root_rot[env_ids])
    root_lin_vel = torch.zeros_like(ref.root_vel[env_ids]) if cfg.zero_root_velocity else ref.root_vel[env_ids].clone()
    root_ang_vel = (
        torch.zeros_like(ref.root_ang_vel[env_ids])
        if cfg.zero_root_velocity
        else ref.root_ang_vel[env_ids].clone()
    )
    root_state = torch.cat([root_pos, root_quat, root_lin_vel, root_ang_vel], dim=-1)

    joint_pos = ref.joint_pos[env_ids].clone() + cmd.init_joint_pos_delta[env_ids]
    if hasattr(robot, "data") and hasattr(robot.data, "soft_joint_pos_limits"):
        limits = robot.data.soft_joint_pos_limits[env_ids]
        joint_pos = torch.clip(joint_pos, limits[:, :, 0], limits[:, :, 1])
    joint_vel = torch.zeros_like(ref.joint_vel[env_ids]) if cfg.zero_joint_velocity else ref.joint_vel[env_ids].clone()

    robot.write_root_state_to_sim(root_state, env_ids=env_ids)
    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

    if cfg.consume_noise_flag:
        cmd.init_noise_applied = True


# ===========================================================================
# C. episode-end bookkeeping
# ===========================================================================


@dataclass
class RecordMotionEpisodeEndCfg:
    """把 episode 结束信息回传给 `MotionRefCommand`。"""
    only_on_terminated: bool = field(default=True)



def record_motion_episode_end(
    env: "ManagerBasedRlEnv",
    env_ids: Tensor | None,
    cfg: RecordMotionEpisodeEndCfg,
    early_termination: Tensor | None = None,
) -> None:
    """将 episode 终止结果反馈给 BeyondMimic command 的 phase sampler。

    约定：
    - `env_ids` 是本次 episode 结束并即将 reset 的环境索引
    - `early_termination` 是对应的 bool mask
    - 如果没显式传入 `early_termination`，则退化为全 False
    """
    if env_ids is None:
        env_ids = _all_env_ids(env)
    if len(env_ids) == 0:
        return

    cmd = _get_beyondmimic_cmd(env)

    if early_termination is None:
        early_termination = torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
    else:
        early_termination = early_termination.to(device=env.device, dtype=torch.bool)

    if cfg.only_on_terminated:
        cmd.record_episode_end(env_ids, early_termination)
    else:
        cmd.record_episode_end(env_ids, early_termination)


__all__ = [
    "ResetToDeepMimicRefCfg", "reset_to_deepmimic_ref",
    "ResetToMotionRefCfg", "reset_to_motion_ref",
    "RecordMotionEpisodeEndCfg", "record_motion_episode_end",
]
