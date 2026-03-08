"""ASE task configuration for HumanoidMimic.

ASE 在任务主体上继续复用 AMP / DeepMimic imitation task，
但训练时相比 AMP 还多了一个关键约束：

- actor 实际接收的是 cat([obs, z])
- z 来自 encoder(disc_obs_ref) 或 prior(obs)

所以这一版 cfg 的职责仍然不是重写任务本体，
而是把 ASE 需要的附加 env/runtime 契约显式标记出来。
"""

from __future__ import annotations

from envs.amp_env_cfg import make_amp_env_cfg
from envs.base_env_cfg import HumanoidMimicEnvCfg
from motions.motion_lib import MotionLib



def make_ase_env_cfg(
    motion_lib: MotionLib,
    *,
    episode_length_s: float = 10.0,
    disc_num_steps: int = 2,
    latent_dim: int = 64,
) -> HumanoidMimicEnvCfg:
    """创建 ASE 任务配置。

    当前阶段直接继承 AMP env cfg：
    - task reward / reset / imitation 主体不变
    - 继续要求 env 提供 `get_disc_obs()`
    - 再额外声明 obs+latent rollout 契约
    """
    cfg = make_amp_env_cfg(
        motion_lib=motion_lib,
        episode_length_s=episode_length_s,
        disc_num_steps=disc_num_steps,
    )

    # ASE 额外约定：runtime 需要支持 latent-conditioned rollout。
    cfg.ase_latent_dim = latent_dim                 # type: ignore[attr-defined]
    cfg.requires_latent_context = True             # type: ignore[attr-defined]
    cfg.policy_obs_mode = "obs_plus_latent"       # type: ignore[attr-defined]
    cfg.latent_source = "encoder_or_prior"        # type: ignore[attr-defined]
    cfg.task_style = "ase"                        # type: ignore[attr-defined]

    return cfg


__all__ = [
    "make_ase_env_cfg",
]
