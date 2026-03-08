"""
learning/models/ase_model.py
------------------------------
ASE（Adversarial Skill Embeddings）模型。

在 AMPModel 基础上新增 Encoder 和 Prior 网络。

ASE 的核心思想
--------------
AMP 学到的是单一风格的"尽量像参考动作"，无法在运行时指定"做哪种技能"。
ASE 引入潜在变量 z（latent code），让 policy 变成条件策略 π(a | obs, z)：

  训练阶段（ASE pretraining）：
    z ← Encoder(disc_obs_from_ref_motion)     从参考片段提取风格
    policy 输入 cat([obs, z])，执行动作
    判别器同样接收 disc_obs，提供 style reward
    Encoder 和 Prior 通过额外 loss 训练：
      - Encoder loss：让 z 尽量保留参考动作的风格信息（对比学习）
      - Prior loss：让 prior 输出的分布接近 Encoder 提取的 z 的后验

  推理阶段（fine-tuning for target task）：
    上层任务 policy 通过 Prior 采样 z 或直接指定 z
    底层 ASE policy 以 (obs, z) 为输入执行动作

网络结构
--------
                               ┌─ actor_mlp(obs_dim + latent_dim) → μ
obs ──────────────────────────┤
                    ┌──────→  └─ critic_mlp(obs_dim + latent_dim) → V
z (latent_dim)  ───┘

disc_obs → encoder_mlp → μ_z, log_std_z  →  DiagGaussian → z（训练时采样）
obs      → prior_mlp   → μ_z, log_std_z  →  DiagGaussian → z（推理时采样）

继承关系
--------
ActorCritic  ←  AMPModel  ←  ASEModel

ASEModel 新增：
  - encoder  : nn.Sequential  输入 disc_obs，输出 z 的 (μ, log_std)
  - prior    : nn.Sequential  输入 obs，    输出 z 的 (μ, log_std)
  - encode(disc_obs)          → (z_mean, z_log_std)
  - sample_prior(obs)         → z
  - compute_enc_loss(...)     → enc_loss（InfoNCE 对比损失）
  - compute_div_loss(...)     → div_loss（鼓励 z 多样性）

注意：ASEModel 的 actor/critic 输入维度变为 obs_dim + latent_dim，
因此 __init__ 需要特殊处理（不能直接传 obs_dim 给父类）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from learning.models.amp_model import AMPModel, AMPModelCfg
from learning.infra.networks import build_mlp
from learning.infra.distributions import DiagGaussian


# ---------------------------------------------------------------------------
# 超参数
# ---------------------------------------------------------------------------


@dataclass
class ASEModelCfg(AMPModelCfg):
    """
    ASE 模型超参数。

    继承 AMPModelCfg，新增 encoder / prior / latent 相关字段。

    Fields
    ------
    latent_dim : int
        潜在变量 z 的维度（论文默认 64）。
    encoder_hidden_dims : List[int]
        Encoder MLP 隐藏层（输入 disc_obs_dim，输出 2*latent_dim）。
    prior_hidden_dims : List[int]
        Prior MLP 隐藏层（输入 obs_dim，输出 2*latent_dim）。
    enc_coef : float
        Encoder loss 的权重系数。
    div_coef : float
        Diversity loss 的权重系数（鼓励 z 覆盖不同技能）。
    """
    latent_dim:          int       = 64
    encoder_hidden_dims: List[int] = field(default_factory=lambda: [1024, 512])
    prior_hidden_dims:   List[int] = field(default_factory=lambda: [512, 256])
    enc_coef:            float     = 5.0
    div_coef:            float     = 0.1


# ---------------------------------------------------------------------------
# ASEModel
# ---------------------------------------------------------------------------


class ASEModel(AMPModel):
    """
    ASE 模型 = AMPModel + Encoder + Prior。

    Parameters
    ----------
    obs_dim : int
        环境观测维度（不含 latent z）。
    act_dim : int
        动作维度（G1 为 29）。
    cfg : ASEModelCfg | None
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        cfg: ASEModelCfg | None = None,
    ) -> None:
        if cfg is None:
            cfg = ASEModelCfg()
        self.ase_cfg = cfg

        # ASE 的 actor/critic 接收 cat([obs, z])，输入维度扩大
        # 调用 AMPModel(父类) 时传入扩展后的 obs_dim
        extended_obs_dim = obs_dim + cfg.latent_dim
        super().__init__(extended_obs_dim, act_dim, cfg)

        # 保存真实 obs_dim（不含 z），prior 网络只看 obs
        self.base_obs_dim = obs_dim

        # ---- Encoder ----
        # 输入：disc_obs（参考动作片段的判别器特征，disc_obs_dim = 146）
        # 输出：z 的均值和 log_std，各 latent_dim 维
        #       → 最终输出 2 * latent_dim，前半是 μ，后半是 log_std
        self.encoder = build_mlp(
            sizes=[cfg.disc_obs_dim] + cfg.encoder_hidden_dims + [2 * cfg.latent_dim],
            activation=cfg.activation,
            output_activation=None,
        )

        # ---- Prior ----
        # 输入：obs（当前环境观测）
        # 输出：z 的均值和 log_std（同 encoder）
        # 推理阶段上层任务调用 sample_prior(obs) 得到 z
        self.prior = build_mlp(
            sizes=[obs_dim] + cfg.prior_hidden_dims + [2 * cfg.latent_dim],
            activation=cfg.activation,
            output_activation=None,
        )

        self._init_encoder_prior_weights()

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def _init_encoder_prior_weights(self) -> None:
        for net in (self.encoder, self.prior):
            layers = [m for m in net.modules() if isinstance(m, nn.Linear)]
            for i, layer in enumerate(layers):
                is_last = i == len(layers) - 1
                gain = 0.1 if is_last else (2.0 ** 0.5)  # 输出层小 gain，防止初始 z 过大
                nn.init.orthogonal_(layer.weight, gain=gain)
                nn.init.constant_(layer.bias, 0.0)

    # ------------------------------------------------------------------
    # Encoder / Prior 前向推理
    # ------------------------------------------------------------------

    def encode(self, disc_obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从判别器观测编码潜在变量 z 的分布参数。

        Parameters
        ----------
        disc_obs : torch.Tensor  [N, disc_obs_dim]
            已归一化的判别器观测（来自参考动作）。

        Returns
        -------
        z_mean    : torch.Tensor  [N, latent_dim]
        z_log_std : torch.Tensor  [N, latent_dim]
        """
        out = self.encoder(disc_obs)                          # [N, 2*latent_dim]
        z_mean, z_log_std = out.chunk(2, dim=-1)              # 各 [N, latent_dim]
        return z_mean, z_log_std

    def sample_encoder(self, disc_obs: torch.Tensor) -> torch.Tensor:
        """
        从 Encoder 分布采样 z（训练阶段使用）。

        Parameters
        ----------
        disc_obs : torch.Tensor  [N, disc_obs_dim]

        Returns
        -------
        z : torch.Tensor  [N, latent_dim]
        """
        z_mean, z_log_std = self.encode(disc_obs)
        dist = DiagGaussian(z_mean, z_log_std)
        return dist.sample()

    def compute_prior(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从当前 obs 计算 Prior 分布参数。

        Parameters
        ----------
        obs : torch.Tensor  [N, base_obs_dim]   ← 不含 z 的原始 obs

        Returns
        -------
        z_mean    : [N, latent_dim]
        z_log_std : [N, latent_dim]
        """
        out = self.prior(obs)                                 # [N, 2*latent_dim]
        z_mean, z_log_std = out.chunk(2, dim=-1)
        return z_mean, z_log_std

    @torch.no_grad()
    def sample_prior(self, obs: torch.Tensor) -> torch.Tensor:
        """
        从 Prior 分布采样 z（推理阶段使用，不更新梯度）。

        Parameters
        ----------
        obs : torch.Tensor  [N, base_obs_dim]

        Returns
        -------
        z : torch.Tensor  [N, latent_dim]
        """
        z_mean, z_log_std = self.compute_prior(obs)
        dist = DiagGaussian(z_mean, z_log_std)
        return dist.sample()

    # ------------------------------------------------------------------
    # ASE Loss 计算
    # ------------------------------------------------------------------

    def compute_enc_loss(
        self,
        z_enc: torch.Tensor,       # [N, latent_dim]  Encoder 采样的 z
        disc_obs_query: torch.Tensor,  # [N, disc_obs_dim]  对应的 query disc_obs
        disc_obs_keys: torch.Tensor,   # [N, disc_obs_dim]  其他样本（负样本）的 disc_obs
    ) -> torch.Tensor:
        """
        InfoNCE 对比损失（Encoder loss）。

        目标：让 z_enc 能正确识别对应的 disc_obs（正样本），
        而不被其他样本（负样本）混淆。

        简化实现：
          z_enc 和 disc_obs_query/keys 都编码后计算余弦相似度，
          用 cross-entropy 拉近正样本、推开负样本。

        Parameters
        ----------
        z_enc : [N, latent_dim]
            Encoder 采样的 z（来自参考动作片段）。
        disc_obs_query : [N, disc_obs_dim]
            与 z_enc 对应的 disc_obs（正样本）。
        disc_obs_keys : [N, disc_obs_dim]
            同一 batch 内其他环境的 disc_obs（负样本）。

        Returns
        -------
        torch.Tensor  scalar
            对比损失。
        """
        # 对 z 做 L2 归一化，方便余弦相似度计算
        z_norm = F.normalize(z_enc, dim=-1)   # [N, latent_dim]

        # 编码正负样本（也通过 encoder，共享参数）
        z_query_mean, _ = self.encode(disc_obs_query)
        z_keys_mean, _  = self.encode(disc_obs_keys)
        z_query = F.normalize(z_query_mean, dim=-1)   # [N, latent_dim]
        z_keys  = F.normalize(z_keys_mean,  dim=-1)   # [N, latent_dim]

        # 计算 z_enc 与所有 query/keys 的相似度（温度系数 τ=1/temperature）
        temperature = 0.1
        # logits[i,j] = z_norm[i] · z_query[j] / temperature
        logits = torch.mm(z_norm, z_query.T) / temperature   # [N, N]
        # 正样本在对角线上（第 i 个 z 对应第 i 个 query）
        labels = torch.arange(z_norm.shape[0], device=z_norm.device)
        enc_loss = F.cross_entropy(logits, labels)

        # 多样性正则：防止 z_keys 塌缩到同一点
        _ = z_keys  # z_keys 在扩展实现中用于加权负样本，这里简化忽略

        return enc_loss

    def compute_div_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        Diversity loss：鼓励不同 z 产生不同的动作。

        ASE 论文：对同一 obs 但不同 z 采样两次动作，
        惩罚两次动作之间的相似性（如果 z 不同，动作也应不同）。

        简化实现：直接最小化 -||a1 - a2|| / ||z1 - z2||，
        鼓励 z 的差异映射到动作的差异。

        Parameters
        ----------
        z1, z2 : [N, latent_dim]   两组不同的潜在编码

        Returns
        -------
        torch.Tensor  scalar   多样性损失（越小表示多样性越好，这里返回负值作为惩罚）
        """
        # 注意：这里只计算 z 层面的多样性损失
        # 完整实现需要对同一 obs + 不同 z 分别过 actor，这在 agent 层完成
        z_diff = (z1 - z2).norm(dim=-1, keepdim=True).clamp(min=1e-8)
        # 鼓励 z 之间差异大（避免 z 空间塌缩）
        div_loss = -torch.log(z_diff).mean()
        return div_loss

    # ------------------------------------------------------------------
    # 便捷属性
    # ------------------------------------------------------------------

    @property
    def latent_dim(self) -> int:
        return self.ase_cfg.latent_dim
