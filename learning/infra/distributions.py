"""
learning/infra/distributions.py
---------------------------------
连续动作空间的高斯策略分布。

背景
----
G1 有 29 个关节，每个关节的动作独立服从高斯分布：
    a_i ~ N(μ_i, σ_i²)   i = 0..28

Actor 网络输出均值向量 μ ∈ R^29，
标准差 σ 通常设为与输入无关的可学习参数（state-independent std），
即 log_std 是 nn.Parameter，形状 [29]。

联合分布的 log_prob = sum_i log p(a_i)，
entropy = sum_i H(N(μ_i, σ_i))。

设计原则
--------
- 薄封装 torch.distributions.Normal，不重新实现数学。
- 提供 PPO 训练需要的 4 个操作：sample / log_prob / entropy / mode。
- clamp_actions 留给调用方（env 或 agent）处理，这里不截断，
  保持 distribution 自身的纯粹性。

使用示例
--------
    from learning.infra.distributions import DiagGaussian

    dist = DiagGaussian(mean, log_std)   # mean: [N,29], log_std: [29]
    actions = dist.sample()              # [N,29]
    lp = dist.log_prob(actions)          # [N]
    ent = dist.entropy()                 # [N]  (平均后作为 entropy bonus)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal


class DiagGaussian:
    """
    对角高斯分布（各维度独立）。

    Parameters
    ----------
    mean : torch.Tensor  [*batch, act_dim]
        Actor 网络输出的均值。
    log_std : torch.Tensor  [act_dim] 或 [*batch, act_dim]
        对数标准差。通常是 nn.Parameter([act_dim])，会自动 broadcast。

    Notes
    -----
    log_std 而非 std 的原因：
    - std 必须 > 0，用 exp(log_std) 可以无约束优化
    - 数值上更稳定，避免 std 在优化初期接近零
    """

    def __init__(self, mean: torch.Tensor, log_std: torch.Tensor) -> None:
        std = log_std.exp()
        self._dist = Normal(mean, std)
        # Normal.entropy() 返回 [*batch, act_dim]，需要对 act_dim 求和

    def sample(self) -> torch.Tensor:
        """
        从分布中采样（重参数化采样，支持梯度）。

        Returns
        -------
        torch.Tensor  [*batch, act_dim]
        """
        return self._dist.rsample()

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        """
        计算给定动作的对数概率（各维度求和）。

        Parameters
        ----------
        actions : torch.Tensor  [*batch, act_dim]

        Returns
        -------
        torch.Tensor  [*batch]
            联合对数概率 = 各维度独立对数概率之和。
        """
        return self._dist.log_prob(actions).sum(dim=-1)

    def entropy(self) -> torch.Tensor:
        """
        分布熵（各维度求和）。

        Returns
        -------
        torch.Tensor  [*batch]

        Notes
        -----
        PPO 的 entropy bonus 通常取 entropy().mean()，
        鼓励 policy 保持探索性，防止过早收敛到确定性策略。
        """
        return self._dist.entropy().sum(dim=-1)

    def mode(self) -> torch.Tensor:
        """
        分布众数（= 均值），用于确定性推理（eval 模式）。

        Returns
        -------
        torch.Tensor  [*batch, act_dim]
        """
        return self._dist.mean


# ---------------------------------------------------------------------------
# 可学习 log_std 参数工厂
# ---------------------------------------------------------------------------


def make_log_std_parameter(
    act_dim: int,
    init_std: float = 1.0,
    device: torch.device | str = "cpu",
) -> nn.Parameter:
    """
    创建 state-independent 的可学习 log_std 参数。

    Parameters
    ----------
    act_dim : int
        动作维度（G1 为 29）。
    init_std : float
        初始标准差（默认 1.0，对应 log_std=0.0）。
    device : torch.device | str

    Returns
    -------
    nn.Parameter  shape [act_dim]

    Usage
    -----
    在 ActorCritic.__init__ 中：
        self.actor_log_std = make_log_std_parameter(act_dim)
    在 forward 中：
        dist = DiagGaussian(actor_mean, self.actor_log_std)
    """
    log_std_init = torch.full(
        (act_dim,),
        fill_value=torch.tensor(init_std).log().item(),
        device=device,
    )
    return nn.Parameter(log_std_init)
