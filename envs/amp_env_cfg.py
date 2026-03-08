"""AMP task configuration for HumanoidMimic.

AMP 在任务侧大体沿用 DeepMimic imitation task：
- command / reset / imitation reward 主体继续复用 DeepMimic 配置
- learning 侧改为 `AMPModel + AMPAgent`
- env 侧需要额外暴露 discriminator observation（disc_obs）接口

所以这一版配置文件的定位是：
- 以 DeepMimic env cfg 为基础
- 显式记录 AMP 对 env 的附加契约
"""

from __future__ import annotations

from envs.base_env_cfg import HumanoidMimicEnvCfg
from envs.deepmimic_env_cfg import make_deepmimic_env_cfg
from motions.motion_features import disc_obs_dim
from motions.motion_lib import MotionLib
from robots.g1_constants import DOF_SIZE



def make_amp_env_cfg(
    motion_lib: MotionLib,
    *,
    episode_length_s: float = 10.0,
    disc_num_steps: int = 2,
) -> HumanoidMimicEnvCfg:
    """创建 AMP 任务配置。

    当前阶段直接复用 DeepMimic 的 imitation task 装配。

    与纯 DeepMimic 的差异，不在 reward/observation 主体，而在于：
    训练时 `AMPAgent.collect_rollout_with_style(...)` 还要求 env 提供：

        env.get_disc_obs() -> Tensor[N, disc_obs_dim]

    因此这里先把这项契约以 cfg 元数据形式显式标记出来，
    方便后续在真正的 env runtime / wrapper 中补齐。
    """
    cfg = make_deepmimic_env_cfg(
        motion_lib=motion_lib,
        episode_length_s=episode_length_s,
    )

    # 记录 AMP 附加需求，供后续 launcher / env wrapper / runtime 检查使用。
    if cfg.metrics is None:
        cfg.metrics = {}

    # 先挂到 cfg 上作为弱约定字段；后续如果定义专门的 runtime cfg schema，
    # 再把这些字段提升为正式 dataclass 成员。
    cfg.amp_disc_obs_dim = disc_obs_dim(DOF_SIZE, num_steps=disc_num_steps)  # type: ignore[attr-defined]
    cfg.amp_disc_num_steps = disc_num_steps                                  # type: ignore[attr-defined]
    cfg.requires_disc_obs = True                                             # type: ignore[attr-defined]
    cfg.task_style = "amp"                                                  # type: ignore[attr-defined]

    return cfg


__all__ = [
    "make_amp_env_cfg",
]
