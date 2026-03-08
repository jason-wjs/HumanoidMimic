"""Concrete HumanoidMimic environment runtime.

这一层负责把三件事真正接起来：
- `HumanoidMimicEnvCfg`：静态配置骨架
- `ManagerBasedRlEnv`：mjlab 的真实 env 生命周期
- `DiscObsRuntimeMixin`：AMP / ASE 所需的运行时接口

当前目标是提供一个最小但闭环的 env 类：
- 对普通 DeepMimic / BeyondMimic 配置保持零侵入
- 对 AMP / ASE 配置自动启用 disc_obs runtime
- 在 reset/step 后维护 discriminator observation history
"""

from __future__ import annotations

from typing import Any
from types import SimpleNamespace

import torch

from mjlab.envs import ManagerBasedRlEnv, VecEnvObs, VecEnvStepReturn

from .base_env_cfg import HumanoidMimicEnvCfg
from .runtime import DiscObsRuntimeCfg, DiscObsRuntimeMixin


class HumanoidMimicEnv(ManagerBasedRlEnv, DiscObsRuntimeMixin):
    """HumanoidMimic 的最小 concrete env。

    这不是 robot-specific 的最终运行环境，而是当前阶段的运行时 glue：
    - 负责承接 `ManagerBasedRlEnv` 的 reset/step 生命周期
    - 读取 cfg 上的 AMP/ASE runtime 契约字段
    - 在需要时暴露 `get_disc_obs()`
    """

    cfg: HumanoidMimicEnvCfg

    @property
    def articulation(self):
        """Standard robot alias used by HumanoidMimic MDP terms.

        mjlab 原生通过 `env.scene["robot"]` 访问机器人实体；
        HumanoidMimic 的 observations / rewards / commands 当前统一使用
        `env.articulation`，这里做一层稳定别名，避免在每个 MDP term 中
        重复写 scene lookup。
        """
        robot = self.scene["robot"]
        data = robot.data
        return SimpleNamespace(
            entity=robot,
            data=data,
            write_root_state_to_sim=robot.write_root_state_to_sim,
            write_joint_state_to_sim=robot.write_joint_state_to_sim,
            root_pos_w=data.root_link_pos_w,
            root_quat_w=data.root_link_quat_w,
            root_lin_vel_w=data.root_link_lin_vel_w,
            root_ang_vel_w=data.root_link_ang_vel_w,
            joint_pos=data.joint_pos,
            joint_vel=data.joint_vel,
            body_pos_w=data.body_link_pos_w,
            body_quat_w=data.body_link_quat_w,
            body_lin_vel_w=data.body_link_lin_vel_w,
            body_ang_vel_w=data.body_link_ang_vel_w,
        )

    def __init__(
        self,
        cfg: HumanoidMimicEnvCfg,
        device: str,
        render_mode: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(cfg=cfg, device=device, render_mode=render_mode, **kwargs)
        self._disc_obs_runtime_enabled = False
        self._maybe_setup_disc_obs_runtime()

    def reset(
        self,
        *,
        seed: int | None = None,
        env_ids: torch.Tensor | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[VecEnvObs, dict]:
        obs, extras = super().reset(seed=seed, env_ids=env_ids, options=options)
        self._refresh_disc_obs_after_env_update()
        return obs, extras

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        step_out = super().step(action)
        self._refresh_disc_obs_after_env_update()
        return step_out

    def has_disc_obs_runtime(self) -> bool:
        return self._disc_obs_runtime_enabled

    def _maybe_setup_disc_obs_runtime(self) -> None:
        requires_disc_obs = bool(getattr(self.cfg, "requires_disc_obs", False))
        if not requires_disc_obs:
            return

        num_steps = int(getattr(self.cfg, "amp_disc_num_steps", 2))
        self.setup_disc_obs_runtime(DiscObsRuntimeCfg(num_steps=num_steps))
        self._disc_obs_runtime_enabled = True

    def _refresh_disc_obs_after_env_update(self) -> None:
        if not self._disc_obs_runtime_enabled:
            return
        self.update_disc_obs_history()


__all__ = ["HumanoidMimicEnv"]
