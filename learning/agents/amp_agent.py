"""
learning/agents/amp_agent.py
------------------------------
AMP Agent（Adversarial Motion Prior）。

在 PPOAgent 基础上增加：
  1. Discriminator 训练（独立 optimizer + LSGAN loss）
  2. Rollout 阶段计算 style reward 并混入 task reward
  3. disc_obs 的在线归一化更新

两个 Optimizer
--------------
actor_critic_opt：更新 actor + critic + log_std（PPO loss）
disc_opt：         更新 discriminator（LSGAN loss）

两个 optimizer 完全独立，互不干扰：
  - 更新 actor/critic 时，disc 参数的梯度为 None（disc_opt 没有 zero_grad）
  - 更新 disc 时，actor/critic 参数的梯度为 None（actor_critic_opt 没有 zero_grad）

LSGAN Discriminator Loss
--------------------------
AMP 使用 Least-Squares GAN（而非 vanilla GAN）：

  真实样本（来自 MotionLib）：  L_real = E[(D(s_ref) - 1)²]   目标让 D→1
  假样本（来自 policy rollout）：L_fake = E[(D(s_policy))²]    目标让 D→0
  总 disc loss = 0.5 * (L_real + L_fake)

梯度惩罚（可选）：
  为了防止判别器过拟合，可以对真实样本的梯度做 L2 惩罚：
  L_gp = E[||∇_x D(x)||²]
  参数：grad_pen_coef（默认 5.0）

Style Reward
------------
  r_style = max(0, 1 - 0.25*(D(s_policy) - 1)²)
  在 rollout 阶段，对每个 env 的当前 disc_obs 计算此奖励
  总奖励 = task_reward * task_rew_coef + style_reward * style_rew_coef
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from learning.agents.ppo_agent import PPOAgent, PPOCfg
from learning.models.amp_model import AMPModel
from motions.motion_features import build_disc_obs
from utils.env_api import extract_actor_obs, merge_done_flags


# ---------------------------------------------------------------------------
# 超参数
# ---------------------------------------------------------------------------


@dataclass
class AMPCfg(PPOCfg):
    """
    AMP 训练超参数。

    继承 PPOCfg，新增判别器相关字段。

    Fields
    ------
    disc_lr : float
        判别器 Adam 学习率（通常比 actor_critic 小）。
    disc_epochs : int
        每次 rollout 后判别器更新轮数（通常 1～2）。
    disc_mini_batch_size : int
        判别器 mini-batch 大小（从 ref + policy 各取一半）。
    grad_pen_coef : float
        梯度惩罚系数（0 表示不使用）。
    task_rew_coef : float
        任务奖励的混合权重。
    style_rew_coef : float
        风格奖励的混合权重。
    """
    disc_lr:              float = 1e-4
    disc_epochs:          int   = 1
    disc_mini_batch_size: int   = 512
    grad_pen_coef:        float = 5.0
    task_rew_coef:        float = 0.5
    style_rew_coef:       float = 0.5


# ---------------------------------------------------------------------------
# AMP Agent
# ---------------------------------------------------------------------------


class AMPAgent(PPOAgent):
    """
    AMP Agent = PPOAgent + Discriminator 训练 + style reward。

    Parameters
    ----------
    model : AMPModel
        必须是 AMPModel 或其子类（包含 disc 网络）。
    obs_dim : int
    act_dim : int
    n_envs : int
    cfg : AMPCfg | None
    device : torch.device | str
    """

    def __init__(
        self,
        model: AMPModel,
        obs_dim: int,
        act_dim: int,
        n_envs: int,
        cfg: AMPCfg | None = None,
        device: torch.device | str = "cuda",
    ) -> None:
        amp_cfg = cfg or AMPCfg()
        # 父类 PPOAgent 初始化 buffer + obs_norm + actor_critic_optimizer
        super().__init__(model, obs_dim, act_dim, n_envs, amp_cfg, device)

        self.amp_cfg = amp_cfg
        # 类型断言：确保传入的是 AMPModel
        assert isinstance(model, AMPModel), "AMPAgent 需要 AMPModel 或其子类"
        self.amp_model: AMPModel = model

        # 判别器独立 optimizer（只更新 disc 参数）
        self.disc_optimizer = optim.Adam(
            self.amp_model.disc_parameters(), lr=amp_cfg.disc_lr
        )

        # 用于存储 rollout 阶段收集的 disc_obs_policy
        # 在 collect_rollout 中填充，在 update_disc 中使用
        self._disc_obs_policy_buf: Optional[torch.Tensor] = None  # [n_steps*n_envs, disc_obs_dim]
        self._disc_obs_ref: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # 外部接口：覆盖父类 update，增加 disc 更新
    # ------------------------------------------------------------------

    def update(self) -> Dict[str, float]:
        """
        完整 AMP 更新：
          1. PPO 更新（actor + critic）
          2. Discriminator 更新（需要调用方提供 disc_obs_ref）

        Returns
        -------
        dict  包含 PPO loss + disc loss 指标。

        Notes
        -----
        disc_obs_ref 通过 set_disc_obs_ref() 在每次 rollout 后传入，
        而不是作为参数传给 update()，这样接口与父类保持一致。
        """
        # Step 1：PPO actor/critic 更新（调用父类逻辑）
        metrics = super().update()

        # Step 2：判别器更新（如果 ref 数据已就绪）
        if self._disc_obs_ref is not None and self._disc_obs_policy_buf is not None:
            disc_metrics = self._update_disc()
            metrics.update(disc_metrics)
        else:
            # 第一轮 rollout 结束前可能没有 ref 数据，跳过
            pass

        return metrics

    def set_disc_obs_ref(self, disc_obs_ref: torch.Tensor) -> None:
        """
        设置本轮判别器训练用的参考数据（真实样本）。

        调用时机：每次 collect_rollout 结束后，由训练脚本
        从 MotionLib 采样并调用此方法。

        Parameters
        ----------
        disc_obs_ref : torch.Tensor  [N, disc_obs_dim]
            来自 MotionLib 的真实动作片段 disc_obs。
        """
        self._disc_obs_ref = disc_obs_ref.to(self.device)

    def collect_rollout_with_style(self, env, motion_lib) -> None:
        """
        带 style reward 的 rollout 收集。

        相比父类 collect_rollout，额外：
          - 从 env 获取 disc_obs（当前 policy 执行的观测特征）
          - 用 disc 计算 style reward，与 task reward 加权混合
          - 从 MotionLib 采样参考帧并构建 disc_obs_ref（真实样本）
          - 把 disc_obs_policy / disc_obs_ref 存起来供判别器训练使用

        Parameters
        ----------
        env : ManagerBasedRlEnv（mjlab）
            需要额外提供 env.get_disc_obs() → [n_envs, disc_obs_dim]。
        motion_lib : MotionLib
            用于采样参考帧并构建 disc_obs_ref。
        """
        self.amp_model.eval()
        self.buffer.reset()

        disc_obs_policy_list = []
        disc_obs_ref_list    = []

        for _ in range(self.amp_cfg.n_steps):
            obs = self._current_obs

            # 归一化 obs
            if self.obs_norm is not None:
                self.obs_norm.update(obs)
                obs_in = self.obs_norm.normalize(obs)
            else:
                obs_in = obs

            # 采样动作
            with torch.no_grad():
                actions, log_probs, values = self.amp_model.act(obs_in)

            # 与环境交互
            next_obs, task_rewards, terminated, truncated, _ = env.step(actions)
            next_obs     = extract_actor_obs(next_obs).to(self.device)
            task_rewards = task_rewards.to(self.device)
            dones        = merge_done_flags(terminated.to(self.device), truncated.to(self.device))

            # policy disc_obs：从 env 获取当前步的判别器特征
            disc_obs = env.get_disc_obs().to(self.device)   # [n_envs, disc_obs_dim]
            disc_obs_policy_list.append(disc_obs)

            # 从 MotionLib 采样等量的参考帧，构建 disc_obs_ref（真实样本）
            with torch.no_grad():
                n_envs     = obs.shape[0]
                ref_ids    = motion_lib.sample_motions(n_envs)
                ref_times0 = motion_lib.sample_time(ref_ids, truncate_time=env.step_dt)
                ref_times1 = ref_times0 + env.step_dt
                ref_frame0 = motion_lib.calc_motion_frame(ref_ids, ref_times0)
                ref_frame1 = motion_lib.calc_motion_frame(ref_ids, ref_times1)
                disc_obs_ref = build_disc_obs([ref_frame0, ref_frame1])   # [n_envs, disc_obs_dim]
            disc_obs_ref_list.append(disc_obs_ref)

            # 更新 disc_obs 归一化统计量（用 policy 样本）
            with torch.no_grad():
                self.amp_model.disc_obs_norm.update(disc_obs)

            # 计算 style reward
            with torch.no_grad():
                style_rewards = self.amp_model.compute_style_reward(disc_obs)  # [n_envs]

            # 混合奖励
            rewards = (
                self.amp_cfg.task_rew_coef  * task_rewards
                + self.amp_cfg.style_rew_coef * style_rewards
            )

            self.buffer.add(obs_in, actions, rewards, dones, values, log_probs)
            self._current_obs = next_obs

        # Bootstrap
        last_obs_in = next_obs
        if self.obs_norm is not None:
            last_obs_in = self.obs_norm.normalize(next_obs)
        with torch.no_grad():
            last_value = self.amp_model.critic(last_obs_in).squeeze(-1)
        self.buffer.compute_returns(last_value, gamma=self.amp_cfg.gamma, lam=self.amp_cfg.lam)

        # 存储供判别器训练使用
        self._disc_obs_policy_buf = torch.cat(disc_obs_policy_list, dim=0)  # [n_steps*n_envs, D]
        self._disc_obs_ref        = torch.cat(disc_obs_ref_list,    dim=0)  # [n_steps*n_envs, D]

    # ------------------------------------------------------------------
    # 判别器更新
    # ------------------------------------------------------------------

    def _update_disc(self) -> Dict[str, float]:
        """
        用 LSGAN loss 训练判别器。

        真实样本（ref）：目标 D → 1
        假样本（policy）：目标 D → 0

        Returns
        -------
        dict  {"loss/disc": float, "loss/disc_real": float, "loss/disc_fake": float}
        """
        self.amp_model.train()

        disc_obs_ref    = self._disc_obs_ref             # [N_ref, disc_obs_dim]
        disc_obs_policy = self._disc_obs_policy_buf      # [N_policy, disc_obs_dim]

        total_disc_loss = 0.0
        total_real_loss = 0.0
        total_fake_loss = 0.0
        num_updates = 0

        # 多轮 mini-batch 更新
        for _ in range(self.amp_cfg.disc_epochs):
            # 随机打乱取 mini-batch
            n = min(disc_obs_ref.shape[0], disc_obs_policy.shape[0])
            idx_ref    = torch.randperm(disc_obs_ref.shape[0],    device=self.device)[:n]
            idx_policy = torch.randperm(disc_obs_policy.shape[0], device=self.device)[:n]

            for start in range(0, n, self.amp_cfg.disc_mini_batch_size):
                end = min(start + self.amp_cfg.disc_mini_batch_size, n)
                ref_batch    = disc_obs_ref[idx_ref[start:end]]
                policy_batch = disc_obs_policy[idx_policy[start:end]]

                disc_loss, real_loss, fake_loss = self._disc_loss_step(ref_batch, policy_batch)

                self.disc_optimizer.zero_grad()
                disc_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.amp_model.disc_parameters(), self.amp_cfg.max_grad_norm
                )
                self.disc_optimizer.step()

                total_disc_loss += disc_loss.item()
                total_real_loss += real_loss.item()
                total_fake_loss += fake_loss.item()
                num_updates     += 1

        n = max(num_updates, 1)
        return {
            "loss/disc":      total_disc_loss / n,
            "loss/disc_real": total_real_loss / n,
            "loss/disc_fake": total_fake_loss / n,
        }

    def _disc_loss_step(
        self,
        ref_batch:    torch.Tensor,  # [B, disc_obs_dim]  真实样本
        policy_batch: torch.Tensor,  # [B, disc_obs_dim]  假样本
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        LSGAN loss 单步计算。

        真实样本：目标让 D → 1，loss = E[(D(x_ref) - 1)²]
        假样本：  目标让 D → 0，loss = E[(D(x_policy))²]
        总 loss = 0.5 * (real_loss + fake_loss) + grad_penalty

        梯度惩罚（Gradient Penalty）：
          对真实样本的梯度做 L2 惩罚，防止判别器在真实数据上过拟合。
          L_gp = E[||∇_x D(x)||²]
          实现：对 ref_batch 开启 requires_grad，过判别器后计算梯度范数。
        """
        # 归一化
        ref_normed    = self.amp_model.disc_obs_norm.normalize(ref_batch)
        policy_normed = self.amp_model.disc_obs_norm.normalize(policy_batch)

        # ---- 真实样本（需要梯度，用于梯度惩罚）----
        ref_normed_grad = ref_normed.detach().requires_grad_(True)
        logit_real = self.amp_model.compute_disc_logit(ref_normed_grad)   # [B, 1]
        real_loss  = 0.5 * (logit_real - 1.0).pow(2).mean()

        # ---- 假样本 ----
        logit_fake = self.amp_model.compute_disc_logit(policy_normed.detach())  # [B, 1]
        fake_loss  = 0.5 * logit_fake.pow(2).mean()

        disc_loss = real_loss + fake_loss

        # ---- 梯度惩罚（可选）----
        if self.amp_cfg.grad_pen_coef > 0.0:
            grad = torch.autograd.grad(
                outputs=logit_real.sum(),
                inputs=ref_normed_grad,
                create_graph=True,
                retain_graph=True,
            )[0]                                        # [B, disc_obs_dim]
            grad_pen = grad.pow(2).sum(dim=-1).mean()  # scalar
            disc_loss = disc_loss + self.amp_cfg.grad_pen_coef * grad_pen

        return disc_loss, real_loss, fake_loss
