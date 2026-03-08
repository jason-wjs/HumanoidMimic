"""
learning/models/actor_critic.py
---------------------------------
PPO Actor-Critic 网络（DeepMimic 阶段使用）。

网络结构
--------
                ┌─ actor_mlp  → μ [act_dim]  ┐
obs [obs_dim] ──┤                             ├→ DiagGaussian(μ, exp(log_std))
                └─ critic_mlp → V  [1]        ┘
                   log_std  ← nn.Parameter [act_dim]（state-independent）

Actor 和 Critic 用各自独立的 MLP，不共享参数。
这是 PPO 的标准配置：共享参数虽然能节省计算，但容易造成
actor 梯度和 critic 梯度相互干扰，训练不稳定。

继承关系
--------
ActorCritic  ←  AMPModel  ←  ASEModel

ActorCritic 负责：
  - actor / critic 前向推理
  - 采样动作（训练 / 推理两种模式）
  - 计算 log_prob、entropy、value

AMPModel 额外负责：
  - discriminator 网络
  - disc_obs 的 forward

ASEModel 额外负责：
  - style encoder
  - latent prior
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from learning.infra.networks import build_mlp
from learning.infra.distributions import DiagGaussian, make_log_std_parameter


# ---------------------------------------------------------------------------
# 超参数 dataclass（mjlab 风格：用 dataclass 代替 argparse dict）
# ---------------------------------------------------------------------------


@dataclass
class ActorCriticCfg:
    """
    ActorCritic 的网络超参数配置。

    用 dataclass 而非 dict：
    - 有类型提示，IDE 能补全
    - 可以用 dataclasses.replace() 做局部覆盖
    - 与 mjlab 的 Cfg 风格一致

    Fields
    ------
    actor_hidden_dims : List[int]
        Actor MLP 隐藏层宽度列表。
    critic_hidden_dims : List[int]
        Critic MLP 隐藏层宽度列表。
    activation : str
        隐藏层激活函数（默认 ELU）。
    init_noise_std : float
        log_std 参数的初始标准差（默认 1.0）。
    """
    actor_hidden_dims:  List[int] = field(default_factory=lambda: [512, 256, 128])
    critic_hidden_dims: List[int] = field(default_factory=lambda: [512, 256, 128])
    activation:         str       = "elu"
    init_noise_std:     float     = 1.0


# ---------------------------------------------------------------------------
# ActorCritic
# ---------------------------------------------------------------------------


class ActorCritic(nn.Module):
    """
    PPO Actor-Critic 网络。

    Parameters
    ----------
    obs_dim : int
        观测维度（env observation space 的大小）。
    act_dim : int
        动作维度（G1 为 29）。
    cfg : ActorCriticCfg
        网络结构超参。

    Attributes
    ----------
    actor  : nn.Sequential   actor MLP（输出 μ）
    critic : nn.Sequential   critic MLP（输出 V，标量）
    log_std : nn.Parameter   [act_dim]，state-independent 对数标准差
    """

    is_recurrent: bool = False  # 兼容 rsl_rl 接口约定

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        cfg: ActorCriticCfg | None = None,
    ) -> None:
        super().__init__()
        if cfg is None:
            cfg = ActorCriticCfg()

        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.cfg = cfg

        # Actor MLP：输出 μ，输出层无激活（线性）
        self.actor = build_mlp(
            sizes=[obs_dim] + cfg.actor_hidden_dims + [act_dim],
            activation=cfg.activation,
            output_activation=None,
        )

        # Critic MLP：输出标量 V，输出层无激活
        self.critic = build_mlp(
            sizes=[obs_dim] + cfg.critic_hidden_dims + [1],
            activation=cfg.activation,
            output_activation=None,
        )

        # State-independent log_std
        self.log_std = make_log_std_parameter(act_dim, init_std=cfg.init_noise_std)

        # 权重初始化：对输出层用较小的 std，使训练初期动作分布接近均匀
        self._init_weights()

    # ------------------------------------------------------------------
    # 权重初始化
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """
        对 MLP 做 orthogonal 初始化。

        - 隐藏层：gain=sqrt(2)（ReLU/ELU 的推荐值）
        - actor 输出层：gain=0.01（让初始 μ 接近零，避免训练初期动作过大）
        - critic 输出层：gain=1.0
        """
        def _init_sequential(net: nn.Sequential, output_gain: float) -> None:
            layers = [m for m in net.modules() if isinstance(m, nn.Linear)]
            for i, layer in enumerate(layers):
                is_last = i == len(layers) - 1
                gain = output_gain if is_last else (2.0 ** 0.5)
                nn.init.orthogonal_(layer.weight, gain=gain)
                nn.init.constant_(layer.bias, 0.0)

        _init_sequential(self.actor, output_gain=0.01)
        _init_sequential(self.critic, output_gain=1.0)

    # ------------------------------------------------------------------
    # 核心前向推理
    # ------------------------------------------------------------------

    def _get_distribution(self, obs: torch.Tensor) -> DiagGaussian:
        """给定 obs，返回动作分布（不采样）。"""
        mean = self.actor(obs)
        return DiagGaussian(mean, self.log_std)

    def act(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        训练模式：从分布采样动作，同时返回 log_prob 和 value。

        Parameters
        ----------
        obs : torch.Tensor  [N, obs_dim]

        Returns
        -------
        actions   : [N, act_dim]   采样动作（重参数化，支持梯度）
        log_probs : [N]            log π(a|s)
        values    : [N]            V(s)

        Notes
        -----
        这三个值在 rollout 阶段全部存入 RolloutBuffer。
        """
        dist = self._get_distribution(obs)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        values = self.critic(obs).squeeze(-1)   # [N,1] → [N]
        return actions, log_probs, values

    @torch.no_grad()
    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        """
        推理模式：返回分布众数（确定性动作），不采样。

        Parameters
        ----------
        obs : torch.Tensor  [N, obs_dim]

        Returns
        -------
        torch.Tensor  [N, act_dim]
        """
        dist = self._get_distribution(obs)
        return dist.mode()

    def evaluate(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Update 阶段：对旧动作重新计算 log_prob / entropy / value。

        PPO 的 clipped surrogate loss 需要：
          - log_prob_new：当前 policy 对旧动作的 log 概率
          - entropy：用于 entropy bonus，鼓励探索
          - values：用于 critic loss（Huber 或 MSE）

        Parameters
        ----------
        obs     : torch.Tensor  [B, obs_dim]
        actions : torch.Tensor  [B, act_dim]   来自 RolloutBuffer 的旧动作

        Returns
        -------
        log_probs : [B]
        entropy   : [B]
        values    : [B]
        """
        dist = self._get_distribution(obs)
        log_probs = dist.log_prob(actions)
        entropy   = dist.entropy()
        values    = self.critic(obs).squeeze(-1)
        return log_probs, entropy, values

    # ------------------------------------------------------------------
    # 属性快捷访问
    # ------------------------------------------------------------------

    @property
    def std(self) -> torch.Tensor:
        """当前策略的标准差（用于日志记录）。"""
        return self.log_std.exp()

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"ActorCritic(\n"
            f"  obs_dim={self.obs_dim}, act_dim={self.act_dim}\n"
            f"  actor={self.cfg.actor_hidden_dims}\n"
            f"  critic={self.cfg.critic_hidden_dims}\n"
            f"  activation={self.cfg.activation}\n"
            f")"
        )
