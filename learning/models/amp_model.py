"""
learning/models/amp_model.py
------------------------------
AMP（Adversarial Motion Prior）模型。

在 ActorCritic 基础上新增 Discriminator 网络。

Discriminator 的作用
--------------------
AMP 不显式计算姿态误差奖励，而是训练一个判别器 D 来区分：
  - 真实样本：从 MotionLib 采样的 disc_obs（reference motion 片段）
  - 假样本：当前 policy 执行产生的 disc_obs

判别器输出 logit → sigmoid → D ∈ (0,1)。
style reward = max(0, 1 - 0.25*(D - 1)²)
当 D=1（判别器认为完全是真实数据）时 style reward 最大 = 1，
当 D=0（明显是假的）时 style reward = 0.75（仍然非零！这是 LSGAN 的特点）。

更常用的简化形式（AMP 论文 Appendix）：
  r_style = -log(1 - D(disc_obs))    ← 这是 GAN reward
  但数值不稳定，实际实现多用 LSGAN (least squares)

Discriminator 网络结构
----------------------
disc_obs [disc_obs_dim] → [hidden...] → logit [1]

disc_obs_dim 由 motion_features.disc_obs_dim(dof_size=29, num_steps=2) = 146 决定。
详见 motions/motion_features.py。

继承关系
--------
ActorCritic  ←  AMPModel  ←  ASEModel

AMPModel 新增：
  - disc          : nn.Sequential   判别器 MLP
  - disc_obs_norm : RunningMeanStd  disc_obs 的在线归一化器
  - compute_disc_logit(disc_obs)    → logit
  - compute_style_reward(disc_obs)  → r_style
  - disc_parameters()               → Iterator（仅判别器参数，用于判别器 optimizer）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, List, Optional

import torch
import torch.nn as nn

from learning.models.actor_critic import ActorCritic, ActorCriticCfg
from learning.infra.networks import build_mlp
from learning.infra.normalizer import RunningMeanStd


# ---------------------------------------------------------------------------
# 超参数
# ---------------------------------------------------------------------------


@dataclass
class AMPModelCfg(ActorCriticCfg):
    """
    AMP 模型超参数。

    继承 ActorCriticCfg，新增判别器相关字段。

    Fields
    ------
    disc_hidden_dims : List[int]
        判别器隐藏层。通常比 actor/critic 浅，因为 disc_obs 维度有限（146）。
    disc_obs_dim : int
        判别器输入维度（由 motion_features.disc_obs_dim 决定，默认 146）。
    """
    disc_hidden_dims: List[int] = field(default_factory=lambda: [1024, 512])
    disc_obs_dim:     int       = 146


# ---------------------------------------------------------------------------
# AMPModel
# ---------------------------------------------------------------------------


class AMPModel(ActorCritic):
    """
    AMP 模型 = ActorCritic + Discriminator。

    Parameters
    ----------
    obs_dim : int
    act_dim : int
    cfg : AMPModelCfg | None
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        cfg: AMPModelCfg | None = None,
    ) -> None:
        if cfg is None:
            cfg = AMPModelCfg()
        # 父类初始化 actor + critic + log_std
        super().__init__(obs_dim, act_dim, cfg)
        self.amp_cfg = cfg

        # ---- Discriminator ----
        # 输入：disc_obs（2帧窗口，heading-local 特征）
        # 输出：标量 logit（sigmoid 后为 D 概率）
        # 输出层无激活（logit，而非概率），loss 函数内部处理 sigmoid
        self.disc = build_mlp(
            sizes=[cfg.disc_obs_dim] + cfg.disc_hidden_dims + [1],
            activation=cfg.activation,
            output_activation=None,
        )
        self._init_disc_weights()

        # ---- disc_obs 归一化器 ----
        # disc_obs 的分布随 policy 变化而漂移，必须在线更新统计量
        # 用 RunningMeanStd 而非固定预计算值
        self.disc_obs_norm = RunningMeanStd(shape=(cfg.disc_obs_dim,))

    # ------------------------------------------------------------------
    # Discriminator 初始化
    # ------------------------------------------------------------------

    def _init_disc_weights(self) -> None:
        """判别器 MLP orthogonal 初始化，输出层 gain=1.0。"""
        layers = [m for m in self.disc.modules() if isinstance(m, nn.Linear)]
        for i, layer in enumerate(layers):
            is_last = i == len(layers) - 1
            gain = 1.0 if is_last else (2.0 ** 0.5)
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.constant_(layer.bias, 0.0)

    # ------------------------------------------------------------------
    # Discriminator 前向推理
    # ------------------------------------------------------------------

    def compute_disc_logit(self, disc_obs: torch.Tensor) -> torch.Tensor:
        """
        计算判别器 logit（未经 sigmoid）。

        Parameters
        ----------
        disc_obs : torch.Tensor  [N, disc_obs_dim]
            已归一化的判别器观测。

        Returns
        -------
        torch.Tensor  [N, 1]
            原始 logit。loss 函数（LSGAN）直接接收 logit。
        """
        return self.disc(disc_obs)

    def compute_style_reward(self, disc_obs: torch.Tensor) -> torch.Tensor:
        """
        从 disc_obs 直接计算 style reward（供 env 调用）。

        流程：
          1. 用 disc_obs_norm 归一化 disc_obs（不更新统计量）
          2. 过判别器得到 logit
          3. sigmoid → D ∈ (0,1)
          4. LSGAN reward = max(0, 1 - 0.25*(D-1)²)

        Parameters
        ----------
        disc_obs : torch.Tensor  [N, disc_obs_dim]
            原始（未归一化）判别器观测。

        Returns
        -------
        torch.Tensor  [N]
            每个环境的 style reward。

        Notes
        -----
        LSGAN reward 公式来自 AMP 论文 Section 4：
            r_style = max(0, 1 - 0.25 * (D - 1)²)
        当 D → 1（骗过判别器）时 r_style → 1（最大）。
        当 D → 0（明显是假的）时 r_style → 0.75。

        相比 GAN reward (-log(1-D))，LSGAN reward 有上界，
        不会在 D→1 时产生无穷大梯度。
        """
        with torch.no_grad():
            disc_obs_norm = self.disc_obs_norm.normalize(disc_obs)
        logit = self.compute_disc_logit(disc_obs_norm)      # [N, 1]
        prob = torch.sigmoid(logit).squeeze(-1)             # [N]
        reward = torch.clamp(1.0 - 0.25 * (prob - 1.0).pow(2), min=0.0)
        return reward

    # ------------------------------------------------------------------
    # 参数分组（用于分开构造 optimizer）
    # ------------------------------------------------------------------

    def actor_critic_parameters(self) -> Iterator[nn.Parameter]:
        """
        返回 actor + critic + log_std 的参数（不含 disc）。

        PPO 的 actor/critic optimizer 只更新这部分。
        """
        for name, param in self.named_parameters():
            if not name.startswith("disc") and not name.startswith("disc_obs_norm"):
                yield param

    def disc_parameters(self) -> Iterator[nn.Parameter]:
        """
        返回 discriminator 的参数（不含 actor/critic）。

        AMP 的 disc optimizer 只更新这部分：
            disc_opt.zero_grad()
            disc_loss.backward()
            disc_opt.step()
        """
        return self.disc.parameters()

    # ------------------------------------------------------------------
    # 便捷属性
    # ------------------------------------------------------------------

    @property
    def disc_obs_dim(self) -> int:
        return self.amp_cfg.disc_obs_dim
