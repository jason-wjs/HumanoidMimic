"""
learning/infra/normalizer.py
-----------------------------
在线运行均值/方差归一化器（RunningMeanStd）。

设计原则
--------
- 纯 PyTorch，无 mjlab / motions 依赖。
- 统计量存为 nn.Module buffer（随模型 state_dict 保存/加载）。
- 支持 GPU，统计更新和归一化都在同一 device 上进行。
- 不用 BatchNorm：BN 依赖 batch size，在 RL 的 mini-batch 更新中不稳定。

使用示例
--------
    from learning.infra.normalizer import RunningMeanStd

    norm = RunningMeanStd(shape=(obs_dim,)).to(device)

    # 训练阶段：每收集到一批 rollout obs 就更新统计量
    norm.update(obs_batch)           # obs_batch: [N, obs_dim]

    # 网络输入前归一化
    obs_normed = norm.normalize(obs_batch)   # 截断到 [-clip_val, clip_val]

    # 推理阶段：不更新统计量
    with torch.no_grad():
        obs_normed = norm.normalize(obs)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RunningMeanStd(nn.Module):
    """
    在线 Welford 算法维护均值和方差。

    Welford 算法是数值稳定的在线均值/方差估计：
        每看到新的一批样本 (batch)，用 Chan's parallel formula 合并统计量，
        避免了先收集所有数据再计算的内存开销，也避免了累加大数时的精度损失。

    Parameters
    ----------
    shape : tuple[int, ...]
        被归一化张量的特征维度，例如 (obs_dim,) 或 (disc_obs_dim,)。
    epsilon : float
        方差下界，防止除以零（默认 1e-8）。
    clip_val : float
        归一化后截断范围 [-clip_val, clip_val]（默认 5.0）。

    Buffers（会随 state_dict 保存）
    --------------------------------
    mean   : [*shape]    当前均值估计
    var    : [*shape]    当前方差估计（无偏）
    count  : scalar      累计样本数（float64 防溢出）
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        epsilon: float = 1e-8,
        clip_val: float = 5.0,
    ) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.clip_val = clip_val

        # 用 register_buffer 而非 nn.Parameter：
        # - 参与 state_dict（checkpoint 时自动保存）
        # - 不参与梯度计算（统计量不是学习参数）
        # - 随 .to(device) 自动迁移到目标设备
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        # count=0 表示"尚未见过任何样本"，首次 update 直接赋值而非合并
        self.register_buffer("count", torch.tensor(0.0, dtype=torch.float64))

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """
        用新一批样本更新统计量（Welford / Chan's parallel formula）。

        Parameters
        ----------
        x : torch.Tensor  shape [N, *shape]
            新样本批次，N 可以为 1。
        """
        # 把输入 reshape 成 [N, *shape]，兼容 [*shape] 单样本输入
        x = x.reshape(-1, *self.mean.shape).float()
        batch_count = x.shape[0]

        batch_mean = x.mean(dim=0)
        # 注意：torch.var 默认 unbiased=True（除以 N-1）；
        # 单样本时 var=nan，用 correction=0 改为除以 N
        batch_var = x.var(dim=0, correction=0) if batch_count > 1 else torch.zeros_like(batch_mean)

        self._update_from_moments(batch_mean, batch_var, batch_count)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        对输入做归一化，然后截断到 [-clip_val, clip_val]。

        不更新统计量，可在推理阶段安全调用。
        若 update() 从未被调用（count==0），直接返回原值（无意义归一化）。
        """
        x = x.float()
        if self.count.item() == 0.0:
            return x.clamp(-self.clip_val, self.clip_val)
        x_normed = (x - self.mean) / torch.sqrt(self.var + self.epsilon)
        return x_normed.clamp(-self.clip_val, self.clip_val)

    def denormalize(self, x_normed: torch.Tensor) -> torch.Tensor:
        """
        归一化的逆变换（value function 输出反归一化时用到）。
        """
        x_normed = x_normed.float()
        return x_normed * torch.sqrt(self.var + self.epsilon) + self.mean

    # ------------------------------------------------------------------
    # 内部实现
    # ------------------------------------------------------------------

    def _update_from_moments(
        self,
        batch_mean: torch.Tensor,
        batch_var: torch.Tensor,
        batch_count: int,
    ) -> None:
        """
        Chan's parallel formula：合并两组统计量。

        设原有 n_a 个样本（均值 μ_a，方差 σ_a²），
        新来   n_b 个样本（均值 μ_b，方差 σ_b²），
        合并后 n = n_a + n_b，
            δ   = μ_b - μ_a
            μ   = μ_a + δ * n_b / n
            M_a = σ_a² * n_a   （二阶矩的分子）
            M_b = σ_b² * n_b
            M   = M_a + M_b + δ² * n_a * n_b / n
            σ²  = M / n
        """
        n_a = self.count.item()
        n_b = float(batch_count)
        n = n_a + n_b

        # 首次更新（n_a == 0）：直接赋值，不做合并，避免虚拟样本污染均值
        if n_a == 0.0:
            self.mean.copy_(batch_mean.float())
            self.var.copy_(batch_var.float())
            self.count.fill_(n_b)
            return

        delta = batch_mean.double() - self.mean.double()
        new_mean = self.mean.double() + delta * (n_b / n)

        m_a = self.var.double() * n_a
        m_b = batch_var.double() * n_b
        m = m_a + m_b + delta.pow(2) * (n_a * n_b / n)
        new_var = m / n

        self.mean.copy_(new_mean.float())
        self.var.copy_(new_var.float())
        self.count.fill_(n)
