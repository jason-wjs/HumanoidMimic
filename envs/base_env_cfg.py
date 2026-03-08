"""Shared environment config skeleton for HumanoidMimic.

这一层的职责不是定义某个具体算法，而是把所有算法共通的 env 结构先搭起来：

- `ManagerBasedRlEnvCfg` 的基本字段
- 共享 observations / rewards / terminations / events 容器
- 为具体算法 cfg 提供一个稳定的 factory 入口

后续：
- `deepmimic_env_cfg.py` 在这里基础上装配 DeepMimic 风格 MDP
- `beyondmimic_env_cfg.py` 在这里基础上装配 BeyondMimic 风格 MDP
- `amp_env_cfg.py` / `ase_env_cfg.py` 再在 imitation task 上做轻量覆盖
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg
from mjlab.viewer import ViewerConfig


@dataclass(kw_only=True)
class HumanoidMimicEnvCfg(ManagerBasedRlEnvCfg):
    """HumanoidMimic 各算法共享的 env cfg 基类。

    这里先不强行绑定某个 robot 资产或地形模板，
    让后续 robot-specific / algo-specific cfg 去填。
    """

    decimation: int = 4
    scene: SceneCfg = field(default_factory=lambda: SceneCfg(num_envs=1, env_spacing=4.0))
    sim: SimulationCfg = field(default_factory=SimulationCfg)
    viewer: ViewerConfig = field(default_factory=ViewerConfig)
    episode_length_s: float = 20.0

    observations: dict[str, ObservationGroupCfg] = field(default_factory=dict)
    actions: dict[str, ActionTermCfg] = field(default_factory=dict)
    events: dict[str, EventTermCfg] = field(default_factory=dict)
    rewards: dict[str, RewardTermCfg] = field(default_factory=dict)
    terminations: dict[str, TerminationTermCfg] = field(default_factory=dict)
    commands: dict[str, CommandTermCfg] = field(default_factory=dict)
    metrics: dict[str, MetricsTermCfg] = field(default_factory=dict)

    is_finite_horizon: bool = False
    scale_rewards_by_dt: bool = True



def make_base_env_cfg() -> HumanoidMimicEnvCfg:
    """创建 HumanoidMimic 的共享 env cfg 骨架。

    当前阶段只返回一个“空但合法”的 manager-based RL env config，
    让后续算法配置文件在此基础上填充：

    - commands
    - observations
    - rewards
    - terminations
    - events
    - actions
    """
    return HumanoidMimicEnvCfg()


__all__ = [
    "HumanoidMimicEnvCfg",
    "make_base_env_cfg",
]
