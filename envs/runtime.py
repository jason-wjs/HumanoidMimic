"""Runtime helpers for HumanoidMimic environments.

这一层不定义新的 MDP 原语，而是补 env 运行时 glue：
- 给 AMP / ASE 提供 `get_disc_obs()` 的标准实现
- 把当前 env 状态封装成 `MotionFrame`，复用 motions.motion_features.build_disc_obs

设计原则：
- 尽量不侵入 mjlab 的 `ManagerBasedRlEnv`
- 先提供 mixin / helper，后续如果需要再升级成自定义 env 子类
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Deque

import torch
from torch import Tensor

from motions.motion_features import build_disc_obs
from motions.motion_lib import MotionFrame

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv



def extract_motion_frame_from_env(env: "ManagerBasedRlEnv") -> MotionFrame:
    """从当前 env.articulation 提取一个与 MotionLib 对齐的 MotionFrame。"""
    art = env.articulation
    return MotionFrame(
        root_pos=art.root_pos_w,
        root_rot=art.root_quat_w,
        root_vel=art.root_lin_vel_w,
        root_ang_vel=art.root_ang_vel_w,
        joint_pos=art.joint_pos,
        joint_vel=art.joint_vel,
        body_pos_w=art.body_pos_w,
        body_quat_w=art.body_quat_w,
        body_lin_vel_w=art.body_lin_vel_w,
        body_ang_vel_w=art.body_ang_vel_w,
    )


@dataclass
class DiscObsRuntimeCfg:
    """AMP / ASE discriminator observation runtime 配置。"""
    num_steps: int = field(default=2)


class DiscObsRuntimeMixin:
    """给 env 提供 `get_disc_obs()` 的轻量 mixin。

    用法：
    - 在自定义 env 子类中继承它
    - reset/step 后调用 `update_disc_obs_history()`
    - 训练器调用 `get_disc_obs()` 获取当前窗口的 discriminator features
    """

    disc_obs_cfg: DiscObsRuntimeCfg
    _disc_frame_history: Deque[MotionFrame]

    def setup_disc_obs_runtime(self, cfg: DiscObsRuntimeCfg | None = None) -> None:
        self.disc_obs_cfg = cfg or DiscObsRuntimeCfg()
        self._disc_frame_history = deque(maxlen=self.disc_obs_cfg.num_steps)

    def update_disc_obs_history(self) -> None:
        frame = extract_motion_frame_from_env(self)
        self._disc_frame_history.append(frame)

    def get_disc_obs(self) -> Tensor:
        if not hasattr(self, "_disc_frame_history") or len(self._disc_frame_history) == 0:
            raise RuntimeError("disc_obs history is empty — call setup_disc_obs_runtime() and update_disc_obs_history() first.")

        frames = list(self._disc_frame_history)
        while len(frames) < self.disc_obs_cfg.num_steps:
            frames.insert(0, frames[0])
        return build_disc_obs(frames)


__all__ = [
    "DiscObsRuntimeCfg",
    "DiscObsRuntimeMixin",
    "extract_motion_frame_from_env",
]
