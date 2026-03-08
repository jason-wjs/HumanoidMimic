"""
learning/agents/ppo_agent.py
------------------------------
PPO Agent（DeepMimic 阶段使用）。

职责划分
--------
Model 层（actor_critic.py）：
  - 网络结构、前向推理、返回张量
  - 不知道训练循环

Agent 层（这里）：
  - 管理 RolloutBuffer、optimizer、RunningMeanStd（obs 归一化）
  - 驱动 rollout → compute_returns → mini-batch update 循环
  - 记录 loss 指标，供外部 logger 使用
  - 不知道 env 的细节（只接收 obs/reward/done 张量）

PPO Clipped Surrogate Loss
---------------------------
importance ratio:  r_t(θ) = π_θ(a|s) / π_θ_old(a|s) = exp(log_prob_new - log_prob_old)

L_CLIP = E[ min(r_t * A_t,  clip(r_t, 1-ε, 1+ε) * A_t) ]
  - 当 r_t > 1+ε 且 A_t > 0：clip 阻止 policy 更新过猛（好动作不会被无限加强）
  - 当 r_t < 1-ε 且 A_t < 0：clip 阻止 policy 更新过猛（坏动作不会被无限惩罚）
  - 结果：每次更新幅度被限制在 ε 范围内，训练更稳定

Value Loss（Critic）
--------------------
L_VF = E[ (V(s) - R_t)² ]     MSE，也可以用 Huber loss
也可以做 value clipping（类似 actor 的 clip），防止 value 更新过猛。

Entropy Bonus
-------------
L_ent = -entropy(π_θ)
添加到总 loss，鼓励 policy 保持多样性，防止过早收敛到确定性策略。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim

from learning.models.actor_critic import ActorCritic, ActorCriticCfg
from learning.infra.buffer import RolloutBuffer
from learning.infra.normalizer import RunningMeanStd
from utils.env_api import extract_actor_obs, merge_done_flags


# ---------------------------------------------------------------------------
# 超参数
# ---------------------------------------------------------------------------


@dataclass
class PPOCfg:
    """
    PPO 训练超参数。

    Fields
    ------
    n_steps : int
        每次 rollout 收集的步数（时间步长度，通常 24-32）。
    n_epochs : int
        每次 rollout 后对 buffer 做几轮 mini-batch 更新（通常 5-10）。
    mini_batch_size : int
        每个 mini-batch 的样本数。
    lr : float
        Adam 学习率。
    clip_param : float
        PPO ε，ratio 截断范围（通常 0.2）。
    value_loss_coef : float
        Critic loss 权重（通常 1.0 或 0.5）。
    entropy_coef : float
        Entropy bonus 权重（通常 0.001～0.01）。
    max_grad_norm : float
        梯度裁剪阈值（防止梯度爆炸，通常 1.0）。
    use_clipped_value_loss : bool
        是否对 value 也做 clip（类似 actor clip，可选）。
    normalize_obs : bool
        是否对 obs 做在线归一化（推荐开启）。
    gamma : float
        GAE 折扣因子。
    lam : float
        GAE λ 参数。
    """
    n_steps:                int   = 24
    n_epochs:               int   = 5
    mini_batch_size:        int   = 4096
    lr:                     float = 1e-4
    clip_param:             float = 0.2
    value_loss_coef:        float = 1.0
    entropy_coef:           float = 0.001
    max_grad_norm:          float = 1.0
    use_clipped_value_loss: bool  = True
    normalize_obs:          bool  = True
    gamma:                  float = 0.99
    lam:                    float = 0.95


# ---------------------------------------------------------------------------
# PPO Agent
# ---------------------------------------------------------------------------


class PPOAgent:
    """
    PPO Agent。

    Parameters
    ----------
    model : ActorCritic
        已创建的模型（包含 actor + critic）。
    obs_dim : int
    act_dim : int
    n_envs : int
        并行环境数。
    cfg : PPOCfg | None
    device : torch.device | str
    """

    def __init__(
        self,
        model: ActorCritic,
        obs_dim: int,
        act_dim: int,
        n_envs: int,
        cfg: PPOCfg | None = None,
        device: torch.device | str = "cuda",
    ) -> None:
        self.model = model.to(device)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.n_envs = n_envs
        self.cfg = cfg or PPOCfg()
        self.device = torch.device(device)

        # Rollout Buffer：预分配 GPU 张量
        self.buffer = RolloutBuffer(
            n_envs=n_envs,
            n_steps=self.cfg.n_steps,
            obs_dim=obs_dim,
            act_dim=act_dim,
            device=self.device,
        )

        # obs 归一化器（可选）
        self.obs_norm: Optional[RunningMeanStd] = None
        if self.cfg.normalize_obs:
            self.obs_norm = RunningMeanStd(shape=(obs_dim,)).to(self.device)

        # Optimizer：actor + critic + log_std 全部参数
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.cfg.lr)

        # 训练状态
        self._current_obs: Optional[torch.Tensor] = None   # [n_envs, obs_dim]

    # ------------------------------------------------------------------
    # 外部接口：供训练脚本调用
    # ------------------------------------------------------------------

    def init_obs(self, obs: torch.Tensor) -> None:
        """训练开始前，传入初始 obs。"""
        self._current_obs = obs.to(self.device)

    @torch.no_grad()
    def collect_rollout(self, env) -> None:
        """
        收集 n_steps 步 rollout 数据，写入 buffer。

        Parameters
        ----------
        env : ManagerBasedRlEnv（mjlab）
            需要实现 .step(actions) → (obs, reward, done, info)。

        Notes
        -----
        此方法在 @torch.no_grad() 下运行：rollout 阶段不需要梯度，
        只有 update 阶段才需要。
        """
        self.model.eval()   # BN/Dropout 的 eval 模式（我们没用，但保留好习惯）
        self.buffer.reset()

        for _ in range(self.cfg.n_steps):
            obs = self._current_obs

            # 归一化 obs（更新统计量 + 归一化）
            if self.obs_norm is not None:
                self.obs_norm.update(obs)
                obs_in = self.obs_norm.normalize(obs)
            else:
                obs_in = obs

            # Actor-Critic 推理：采样动作 + 估计 value
            actions, log_probs, values = self.model.act(obs_in)

            # 与环境交互
            next_obs, rewards, terminated, truncated, _ = env.step(actions)
            next_obs = extract_actor_obs(next_obs).to(self.device)
            rewards  = rewards.to(self.device)
            dones    = merge_done_flags(terminated.to(self.device), truncated.to(self.device))

            self.buffer.add(obs_in, actions, rewards, dones, values, log_probs)
            self._current_obs = next_obs

        # Bootstrap：用最后一步的 next_obs 估计 last_value
        last_obs_in = next_obs
        if self.obs_norm is not None:
            last_obs_in = self.obs_norm.normalize(next_obs)
        last_value = self.model.critic(last_obs_in).squeeze(-1)

        # 计算 GAE advantage 和 return
        self.buffer.compute_returns(last_value, gamma=self.cfg.gamma, lam=self.cfg.lam)

    def update(self) -> Dict[str, float]:
        """
        对 buffer 中的数据执行 n_epochs 轮 PPO 更新。

        Returns
        -------
        dict
            训练指标，供 logger 记录：
            {
                "loss/actor":   float,
                "loss/critic":  float,
                "loss/entropy": float,
                "misc/mean_std": float,   当前策略标准差均值
                "misc/clip_frac": float,  被 clip 的 ratio 比例
            }
        """
        self.model.train()

        total_actor_loss   = 0.0
        total_critic_loss  = 0.0
        total_entropy_loss = 0.0
        total_clip_frac    = 0.0
        num_updates        = 0

        for _ in range(self.cfg.n_epochs):
            for batch in self.buffer.mini_batches(self.cfg.mini_batch_size):
                actor_loss, critic_loss, entropy_loss, clip_frac = self._ppo_step(batch)

                loss = (
                    actor_loss
                    + self.cfg.value_loss_coef * critic_loss
                    + self.cfg.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                # 梯度裁剪：防止某些 mini-batch 梯度过大破坏已学到的参数
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                total_actor_loss   += actor_loss.item()
                total_critic_loss  += critic_loss.item()
                total_entropy_loss += entropy_loss.item()
                total_clip_frac    += clip_frac
                num_updates        += 1

        n = max(num_updates, 1)
        return {
            "loss/actor":    total_actor_loss   / n,
            "loss/critic":   total_critic_loss  / n,
            "loss/entropy":  total_entropy_loss / n,
            "misc/mean_std": self.model.std.mean().item(),
            "misc/clip_frac": total_clip_frac   / n,
        }

    # ------------------------------------------------------------------
    # 推理接口
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_action(self, obs: torch.Tensor) -> torch.Tensor:
        """
        推理模式：返回确定性动作（均值）。

        Parameters
        ----------
        obs : torch.Tensor  [N, obs_dim]  原始（未归一化）obs

        Returns
        -------
        torch.Tensor  [N, act_dim]
        """
        if self.obs_norm is not None:
            obs = self.obs_norm.normalize(obs.to(self.device))
        return self.model.act_inference(obs)

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """保存模型、归一化器、optimizer 状态。"""
        torch.save({
            "model": self.model.state_dict(),
            "obs_norm": self.obs_norm.state_dict() if self.obs_norm else None,
            "optimizer": self.optimizer.state_dict(),
        }, path)

    def load(self, path: str) -> None:
        """从 checkpoint 恢复。"""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        if self.obs_norm and ckpt["obs_norm"] is not None:
            self.obs_norm.load_state_dict(ckpt["obs_norm"])
        self.optimizer.load_state_dict(ckpt["optimizer"])

    # ------------------------------------------------------------------
    # 内部：单步 PPO 更新
    # ------------------------------------------------------------------

    def _ppo_step(self, batch):
        """
        对一个 mini-batch 计算 PPO loss。

        Returns
        -------
        actor_loss  : scalar tensor
        critic_loss : scalar tensor
        entropy_loss: scalar tensor（负熵，最小化 → 最大化熵）
        clip_frac   : float  被 clip 的 ratio 占比（监控用）
        """
        log_probs_new, entropy, values_new = self.model.evaluate(
            batch.obs, batch.actions
        )

        # ---- Actor loss（PPO clip）----
        # ratio = π_new(a|s) / π_old(a|s) = exp(log_prob_new - log_prob_old)
        ratio = torch.exp(log_probs_new - batch.log_probs_old)

        surr1 = ratio * batch.advantages
        surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_param, 1.0 + self.cfg.clip_param) * batch.advantages
        actor_loss = -torch.min(surr1, surr2).mean()

        # clip fraction（监控 policy 更新是否过大）
        clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_param).float().mean().item()

        # ---- Critic loss ----
        if self.cfg.use_clipped_value_loss:
            # Value clipping：防止 critic 更新过猛（与 PPO actor clip 类比）
            values_clipped = batch.values_old + torch.clamp(
                values_new - batch.values_old,
                -self.cfg.clip_param,
                self.cfg.clip_param,
            )
            critic_loss = torch.max(
                (values_new    - batch.returns).pow(2),
                (values_clipped - batch.returns).pow(2),
            ).mean()
        else:
            critic_loss = (values_new - batch.returns).pow(2).mean()

        # ---- Entropy loss（最大化熵 = 最小化负熵）----
        entropy_loss = -entropy.mean()

        return actor_loss, critic_loss, entropy_loss, clip_frac
