"""
learning/infra/buffer.py
-------------------------
PPO Rollout Buffer（含 GAE advantage 估计）。

背景
----
PPO 训练循环：

    for iter in range(num_iters):
        # --- Rollout 阶段 ---
        buf = RolloutBuffer(n_envs, n_steps, obs_dim, act_dim, device)
        for t in range(n_steps):
            obs, action, reward, done, value, log_prob = env.step(policy)
            buf.add(obs, action, reward, done, value, log_prob)
        last_value = critic(last_obs)        # bootstrap
        buf.compute_returns(last_value, gamma, lam)

        # --- Update 阶段 ---
        for batch in buf.mini_batches(mini_batch_size):
            loss = ppo_loss(batch)
            optimizer.step(loss)

设计原则
--------
- 预分配 GPU 张量，避免 rollout 阶段频繁 torch.stack。
- GAE（Generalized Advantage Estimation）在收集完一轮 rollout 后一次性计算。
- mini_batches 随机打乱，返回扁平化 [N*T, dim] 的切片。
- 不存储 next_obs（PPO 不需要，与 off-policy 算法的 replay buffer 不同）。

GAE 公式
--------
δ_t   = r_t + γ * V(s_{t+1}) * (1 - done_t) - V(s_t)
A_t   = δ_t + γλ * (1 - done_t) * A_{t+1}     （从后往前递推）
Ret_t = A_t + V(s_t)

参数含义：
- γ (gamma)：折扣因子，控制对未来奖励的重视程度（通常 0.99）
- λ (lam)：GAE 平滑参数，λ=1 退化为 Monte Carlo，λ=0 退化为 TD(0)（通常 0.95）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generator, Optional

import torch


# ---------------------------------------------------------------------------
# Mini-batch 数据容器
# ---------------------------------------------------------------------------


@dataclass
class RolloutBatch:
    """
    一个 PPO mini-batch 的所有字段。

    所有张量形状均为 [B, dim]，其中 B 是 mini-batch 大小。
    """
    obs: torch.Tensor           # [B, obs_dim]
    actions: torch.Tensor       # [B, act_dim]
    log_probs_old: torch.Tensor # [B]        采样时的旧 log_prob
    advantages: torch.Tensor    # [B]        GAE 优势（已归一化）
    returns: torch.Tensor       # [B]        GAE 回报 = advantage + value
    values_old: torch.Tensor    # [B]        采样时的旧 value 估计


# ---------------------------------------------------------------------------
# Rollout Buffer
# ---------------------------------------------------------------------------


class RolloutBuffer:
    """
    PPO Rollout Buffer。

    Parameters
    ----------
    n_envs : int
        并行环境数（mjlab 通常 4096）。
    n_steps : int
        每次 rollout 收集的步数（通常 24 或 32）。
    obs_dim : int
        观测维度。
    act_dim : int
        动作维度（G1 为 29）。
    device : torch.device | str
        所有张量分配到的设备。

    Notes
    -----
    存储布局：所有字段预分配为 [n_steps, n_envs, dim]。
    compute_returns 后，advantages 归一化为 zero-mean unit-std。
    mini_batches 把 [n_steps, n_envs] 展平为 [n_steps*n_envs]，随机打乱后切片。
    """

    def __init__(
        self,
        n_envs: int,
        n_steps: int,
        obs_dim: int,
        act_dim: int,
        device: torch.device | str,
    ) -> None:
        self.n_envs = n_envs
        self.n_steps = n_steps
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = torch.device(device)
        self._ptr = 0          # 当前写入位置（步数维度）
        self._full = False

        # 预分配存储张量
        # 形状：[n_steps, n_envs, dim]（步数在前，方便 GAE 从后往前遍历）
        self.obs        = torch.zeros(n_steps, n_envs, obs_dim, device=self.device)
        self.actions    = torch.zeros(n_steps, n_envs, act_dim, device=self.device)
        self.rewards    = torch.zeros(n_steps, n_envs,          device=self.device)
        self.dones      = torch.zeros(n_steps, n_envs,          device=self.device)
        self.values     = torch.zeros(n_steps, n_envs,          device=self.device)
        self.log_probs  = torch.zeros(n_steps, n_envs,          device=self.device)

        # 由 compute_returns 填充
        self.advantages: Optional[torch.Tensor] = None  # [n_steps, n_envs]
        self.returns:    Optional[torch.Tensor] = None  # [n_steps, n_envs]

    # ------------------------------------------------------------------
    # Rollout 阶段：逐步写入
    # ------------------------------------------------------------------

    def add(
        self,
        obs: torch.Tensor,       # [n_envs, obs_dim]
        actions: torch.Tensor,   # [n_envs, act_dim]
        rewards: torch.Tensor,   # [n_envs]
        dones: torch.Tensor,     # [n_envs]   episode 终止标志（0/1）
        values: torch.Tensor,    # [n_envs]   critic 输出
        log_probs: torch.Tensor, # [n_envs]   policy log_prob
    ) -> None:
        """写入一步数据。"""
        t = self._ptr
        self.obs[t]       = obs
        self.actions[t]   = actions
        self.rewards[t]   = rewards
        self.dones[t]     = dones
        self.values[t]    = values
        self.log_probs[t] = log_probs

        self._ptr += 1
        if self._ptr >= self.n_steps:
            self._full = True
            self._ptr = 0   # 循环写（但正常用法是 compute_returns 后重置）

    def reset(self) -> None:
        """清空 buffer，准备下一轮 rollout。"""
        self._ptr = 0
        self._full = False
        self.advantages = None
        self.returns = None

    # ------------------------------------------------------------------
    # Rollout 结束：计算 GAE
    # ------------------------------------------------------------------

    @torch.no_grad()
    def compute_returns(
        self,
        last_value: torch.Tensor,  # [n_envs]  最后一步之后的 critic 估计（bootstrap）
        gamma: float = 0.99,
        lam: float = 0.95,
    ) -> None:
        """
        用 GAE 计算 advantage 和 return。

        从最后一步往前递推：
            gae = 0
            for t in reversed(range(n_steps)):
                next_val  = last_value if t==n_steps-1 else values[t+1]
                next_done = 0          if t==n_steps-1 else dones[t+1]
                delta = rewards[t] + gamma * next_val * (1-next_done) - values[t]
                gae   = delta + gamma * lam * (1-next_done) * gae
                advantages[t] = gae
            returns = advantages + values

        Parameters
        ----------
        last_value : torch.Tensor  [n_envs]
            Rollout 结束后的下一步状态的 critic 估计，用于 bootstrap。
            如果最后一步 done=True，则 last_value 会被 done mask 置零。
        gamma : float
            折扣因子。
        lam : float
            GAE λ 参数。
        """
        advantages = torch.zeros_like(self.rewards)  # [n_steps, n_envs]
        gae = torch.zeros(self.n_envs, device=self.device)

        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_non_terminal = 1.0 - self.dones[t]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[t + 1]
                next_value = self.values[t + 1]

            delta = (
                self.rewards[t]
                + gamma * next_value * next_non_terminal
                - self.values[t]
            )
            gae = delta + gamma * lam * next_non_terminal * gae
            advantages[t] = gae

        self.advantages = advantages
        self.returns = advantages + self.values

    # ------------------------------------------------------------------
    # Update 阶段：生成 mini-batch
    # ------------------------------------------------------------------

    def mini_batches(
        self,
        mini_batch_size: int,
    ) -> Generator[RolloutBatch, None, None]:
        """
        随机打乱后，按 mini_batch_size 切分，yield RolloutBatch。

        扁平化顺序：[n_steps, n_envs] → [n_steps * n_envs]，
        再随机排列索引后切片。

        Parameters
        ----------
        mini_batch_size : int
            每个 mini-batch 的样本数。

        Yields
        ------
        RolloutBatch
            包含归一化后的 advantage。

        Raises
        ------
        RuntimeError
            如果 compute_returns 还没有被调用。
        """
        if self.advantages is None or self.returns is None:
            raise RuntimeError("请先调用 compute_returns() 再生成 mini-batch。")

        total = self.n_steps * self.n_envs

        # 扁平化所有字段：[n_steps, n_envs, dim] → [total, dim]
        obs_flat       = self.obs.reshape(total, self.obs_dim)
        actions_flat   = self.actions.reshape(total, self.act_dim)
        log_probs_flat = self.log_probs.reshape(total)
        values_flat    = self.values.reshape(total)
        adv_flat       = self.advantages.reshape(total)
        ret_flat       = self.returns.reshape(total)

        # Advantage 归一化（zero-mean, unit-std）
        # 原因：PPO 的 clipping 超参 ε 假设 advantage 量纲在 [-1,1] 附近，
        # 归一化后 ε=0.2 才有意义。
        adv_normalized = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        # 随机排列索引
        indices = torch.randperm(total, device=self.device)

        for start in range(0, total, mini_batch_size):
            end = min(start + mini_batch_size, total)
            idx = indices[start:end]
            yield RolloutBatch(
                obs=obs_flat[idx],
                actions=actions_flat[idx],
                log_probs_old=log_probs_flat[idx],
                advantages=adv_normalized[idx],
                returns=ret_flat[idx],
                values_old=values_flat[idx],
            )
