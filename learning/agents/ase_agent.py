"""
learning/agents/ase_agent.py
------------------------------
ASE Agent（Adversarial Skill Embeddings）。

在 AMPAgent 基础上增加：
  1. Encoder 训练（InfoNCE 对比损失）
  2. Prior 训练（KL 散度，让 prior 接近 encoder 后验）
  3. Rollout 阶段：从 Encoder 采样 z，拼接到 obs

四个 Optimizer
--------------
actor_critic_opt  : 更新 actor + critic（PPO，输入 obs+z）
disc_opt          : 更新 discriminator（LSGAN）
encoder_opt       : 更新 encoder（InfoNCE）
prior_opt         : 更新 prior（KL loss）

训练流程
--------
rollout 阶段（无梯度）：
  for each step:
    z ← encoder.sample(disc_obs_ref)      从参考动作提取风格
    obs_ext = cat([obs, z])               扩展 obs
    actions, log_probs, values ← actor(obs_ext)
    style_reward ← disc(disc_obs_policy)
    rewards = task_rew_coef * r_task + style_rew_coef * r_style

update 阶段（有梯度）：
  1. PPO 更新（actor + critic，obs 已经含 z）
  2. Disc 更新（LSGAN）
  3. Encoder 更新（InfoNCE）
  4. Prior 更新（KL loss between prior(obs) and encoder posterior(disc_obs_ref)）

Prior KL Loss
-------------
目标：让 Prior(z|obs) 尽量接近 Encoder(z|disc_obs_ref) 的后验分布，
使得推理时不需要 Encoder 也能生成合理的 z。

KL(Encoder || Prior) = E_z[log E(z|disc_obs) - log P(z|obs)]
  = - E_z[log P(z|obs)] + const（对 Prior 参数求梯度时 const 无关）

简化实现：
  z_enc = encoder.sample(disc_obs_ref)   reparameterized
  prior_log_prob = prior.log_prob(z_enc | obs)
  prior_loss = -prior_log_prob.mean()    最大化 prior 对 encoder 样本的似然
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from learning.agents.amp_agent import AMPAgent, AMPCfg
from learning.models.ase_model import ASEModel
from learning.infra.distributions import DiagGaussian
from motions.motion_features import build_disc_obs
from utils.env_api import extract_actor_obs, merge_done_flags


# ---------------------------------------------------------------------------
# 超参数
# ---------------------------------------------------------------------------


@dataclass
class ASECfg(AMPCfg):
    """
    ASE 训练超参数。

    继承 AMPCfg，新增 encoder / prior 相关字段。

    Fields
    ------
    enc_lr : float
        Encoder 学习率。
    prior_lr : float
        Prior 学习率。
    enc_epochs : int
        每次 rollout 后 encoder 更新轮数。
    prior_epochs : int
        每次 rollout 后 prior 更新轮数。
    enc_coef : float
        InfoNCE loss 权重（透传给 ASEModel.ase_cfg.enc_coef）。
    div_coef : float
        Diversity loss 权重。
    prior_kl_coef : float
        KL loss 权重（prior 对 encoder 后验的监督强度）。
    """
    enc_lr:        float = 1e-4
    prior_lr:      float = 1e-4
    enc_epochs:    int   = 1
    prior_epochs:  int   = 1
    enc_coef:      float = 5.0
    div_coef:      float = 0.1
    prior_kl_coef: float = 1.0


# ---------------------------------------------------------------------------
# ASE Agent
# ---------------------------------------------------------------------------


class ASEAgent(AMPAgent):
    """
    ASE Agent = AMPAgent + Encoder 训练 + Prior 训练 + z 注入 rollout。

    Parameters
    ----------
    model : ASEModel
        必须是 ASEModel（含 encoder + prior）。
    obs_dim : int
        真实 obs 维度（不含 z）。
    act_dim : int
    n_envs : int
    cfg : ASECfg | None
    device : torch.device | str
    """

    def __init__(
        self,
        model: ASEModel,
        obs_dim: int,
        act_dim: int,
        n_envs: int,
        cfg: ASECfg | None = None,
        device: torch.device | str = "cuda",
    ) -> None:
        ase_cfg = cfg or ASECfg()
        extended_obs_dim = obs_dim + model.latent_dim

        # 先按“原始 obs 维度”初始化 AMP 基座：
        # - obs_norm 统计的是原始 obs（不含 z）
        # - 之后把 rollout buffer 明确替换成扩展维度版本
        super().__init__(model, obs_dim, act_dim, n_envs, ase_cfg, device)

        # ASE 的 PPO buffer 需要存储 actor 真正看到的 obs_ext = [obs; z]
        from learning.infra.buffer import RolloutBuffer

        self.obs_dim = extended_obs_dim
        self.buffer = RolloutBuffer(
            n_envs=n_envs,
            n_steps=self.cfg.n_steps,
            obs_dim=extended_obs_dim,
            act_dim=act_dim,
            device=self.device,
        )

        self.ase_cfg = ase_cfg
        assert isinstance(model, ASEModel), "ASEAgent 需要 ASEModel"
        self.ase_model: ASEModel = model
        self.base_obs_dim = obs_dim   # 不含 z 的原始 obs 维度

        # Encoder optimizer（只更新 encoder 参数）
        self.encoder_optimizer = optim.Adam(
            self.ase_model.encoder.parameters(), lr=ase_cfg.enc_lr
        )
        # Prior optimizer（只更新 prior 参数）
        self.prior_optimizer = optim.Adam(
            self.ase_model.prior.parameters(), lr=ase_cfg.prior_lr
        )

    # ------------------------------------------------------------------
    # 覆盖 collect_rollout_with_style：在 obs 里注入 z
    # ------------------------------------------------------------------

    def collect_rollout_with_style(self, env, motion_lib) -> None:
        """
        带 z 注入的 rollout 收集。

        相比 AMPAgent，区别在于：
          - 每步从 Encoder 采样 z（基于参考动作 disc_obs_ref）
          - 将 cat([obs, z]) 作为 actor 输入（而不是纯 obs）
          - buffer 存储的 obs 已经是 [obs; z] 拼接后的版本
        """
        self.ase_model.eval()
        self.buffer.reset()

        disc_obs_policy_list = []
        disc_obs_ref_list    = []

        for _ in range(self.ase_cfg.n_steps):
            obs = self._current_obs  # [n_envs, base_obs_dim]
            n_envs = obs.shape[0]

            # ---- 从 MotionLib 采样参考帧，构建 disc_obs_ref，提取 z ----
            with torch.no_grad():
                ref_ids    = motion_lib.sample_motions(n_envs)
                ref_times0 = motion_lib.sample_time(ref_ids, truncate_time=env.step_dt)
                ref_times1 = ref_times0 + env.step_dt
                ref_frame0 = motion_lib.calc_motion_frame(ref_ids, ref_times0)
                ref_frame1 = motion_lib.calc_motion_frame(ref_ids, ref_times1)
                disc_obs_ref = build_disc_obs([ref_frame0, ref_frame1])  # [n_envs, disc_obs_dim]

                # 归一化 disc_obs_ref 再过 encoder
                disc_obs_ref_norm = self.ase_model.disc_obs_norm.normalize(disc_obs_ref)
                z = self.ase_model.sample_encoder(disc_obs_ref_norm)  # [n_envs, latent_dim]

            # 归一化 obs（原始维度）
            if self.obs_norm is not None:
                self.obs_norm.update(obs)
                obs_normed = self.obs_norm.normalize(obs)
            else:
                obs_normed = obs

            # 拼接 z，构成 actor 真实输入
            obs_ext = torch.cat([obs_normed, z], dim=-1)   # [n_envs, base_obs_dim + latent_dim]

            with torch.no_grad():
                actions, log_probs, values = self.ase_model.act(obs_ext)

            # 与环境交互
            next_obs, task_rewards, terminated, truncated, _ = env.step(actions)
            next_obs     = extract_actor_obs(next_obs).to(self.device)
            task_rewards = task_rewards.to(self.device)
            dones        = merge_done_flags(terminated.to(self.device), truncated.to(self.device))

            # disc_obs_policy
            disc_obs_policy = env.get_disc_obs().to(self.device)
            disc_obs_policy_list.append(disc_obs_policy)
            disc_obs_ref_list.append(disc_obs_ref)

            with torch.no_grad():
                self.ase_model.disc_obs_norm.update(disc_obs_policy)
                style_rewards = self.ase_model.compute_style_reward(disc_obs_policy)

            rewards = (
                self.ase_cfg.task_rew_coef  * task_rewards
                + self.ase_cfg.style_rew_coef * style_rewards
            )

            # buffer 存的 obs 是 obs_ext（含 z），PPO update 时直接用
            self.buffer.add(obs_ext, actions, rewards, dones, values, log_probs)
            self._current_obs = next_obs

        # Bootstrap：最后一步也需要采样 z
        with torch.no_grad():
            last_obs_in = next_obs
            if self.obs_norm is not None:
                last_obs_in = self.obs_norm.normalize(next_obs)

            last_ref_ids    = motion_lib.sample_motions(next_obs.shape[0])
            last_ref_times0 = motion_lib.sample_time(last_ref_ids, truncate_time=env.step_dt)
            last_ref_times1 = last_ref_times0 + env.step_dt
            last_ref_f0     = motion_lib.calc_motion_frame(last_ref_ids, last_ref_times0)
            last_ref_f1     = motion_lib.calc_motion_frame(last_ref_ids, last_ref_times1)
            last_disc_ref   = build_disc_obs([last_ref_f0, last_ref_f1])
            last_disc_norm  = self.ase_model.disc_obs_norm.normalize(last_disc_ref)
            last_z          = self.ase_model.sample_encoder(last_disc_norm)
            last_obs_ext    = torch.cat([last_obs_in, last_z], dim=-1)
            last_value      = self.ase_model.critic(last_obs_ext).squeeze(-1)

        self.buffer.compute_returns(last_value, gamma=self.ase_cfg.gamma, lam=self.ase_cfg.lam)

        self._disc_obs_policy_buf = torch.cat(disc_obs_policy_list, dim=0)
        self._disc_obs_ref_buf    = torch.cat(disc_obs_ref_list,    dim=0)
        self._disc_obs_ref        = self._disc_obs_ref_buf

    # ------------------------------------------------------------------
    # 覆盖 update：增加 encoder + prior 更新
    # ------------------------------------------------------------------

    def update(self) -> Dict[str, float]:
        """
        完整 ASE 更新：
          1. PPO 更新（actor + critic，obs 含 z）
          2. Disc 更新（LSGAN）
          3. Encoder 更新（InfoNCE）
          4. Prior 更新（KL loss）
        """
        # Steps 1 + 2：PPO + Disc（父类已实现）
        metrics = super().update()

        # Step 3：Encoder 更新
        if hasattr(self, "_disc_obs_ref_buf") and self._disc_obs_ref_buf is not None:
            enc_metrics   = self._update_encoder()
            prior_metrics = self._update_prior()
            metrics.update(enc_metrics)
            metrics.update(prior_metrics)

        return metrics

    # ------------------------------------------------------------------
    # Encoder 更新
    # ------------------------------------------------------------------

    def _update_encoder(self) -> Dict[str, float]:
        """
        用 InfoNCE 对比损失训练 Encoder。

        目标：给定 disc_obs_ref，Encoder 应该能提取一致的风格编码 z，
        使得同一风格的 z 相似、不同风格的 z 相异。
        """
        self.ase_model.train()
        total_enc_loss = 0.0
        num_updates = 0

        disc_obs_ref = self._disc_obs_ref_buf   # [N, disc_obs_dim]
        n = disc_obs_ref.shape[0]

        for _ in range(self.ase_cfg.enc_epochs):
            idx = torch.randperm(n, device=self.device)
            for start in range(0, n, self.ase_cfg.disc_mini_batch_size):
                end = min(start + self.ase_cfg.disc_mini_batch_size, n)
                batch = disc_obs_ref[idx[start:end]]

                # 从 encoder 采样 z
                batch_norm = self.ase_model.disc_obs_norm.normalize(batch)
                z_mean, z_log_std = self.ase_model.encode(batch_norm)
                dist_enc = DiagGaussian(z_mean, z_log_std)
                z_enc = dist_enc.sample()   # [B, latent_dim]（重参数化）

                # InfoNCE loss：z_enc 作为 query，batch_norm 作为正样本 key
                # 随机取同 batch 内其他样本作为负样本
                shuffled_idx = torch.randperm(batch.shape[0], device=self.device)
                enc_loss = self.ase_model.compute_enc_loss(
                    z_enc,
                    disc_obs_query=batch_norm,
                    disc_obs_keys=batch_norm[shuffled_idx],
                )
                enc_loss = self.ase_cfg.enc_coef * enc_loss

                self.encoder_optimizer.zero_grad()
                enc_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.ase_model.encoder.parameters(), self.ase_cfg.max_grad_norm
                )
                self.encoder_optimizer.step()

                total_enc_loss += enc_loss.item()
                num_updates += 1

        n_up = max(num_updates, 1)
        return {"loss/encoder": total_enc_loss / n_up}

    # ------------------------------------------------------------------
    # Prior 更新
    # ------------------------------------------------------------------

    def _update_prior(self) -> Dict[str, float]:
        """
        用 KL loss 训练 Prior。

        目标：Prior(z|obs) 的分布尽量接近 Encoder(z|disc_obs_ref)，
        使推理时只用 obs 也能生成合理的 z。

        实现：
          从 buffer 中取 obs（不含 z），提取前 base_obs_dim 维；
          同时取对应的 disc_obs_ref；
          计算 prior_loss = -E_{z ~ Enc}[log P(z|obs)]。
        """
        self.ase_model.train()
        total_prior_loss = 0.0
        num_updates = 0

        # buffer 中的 obs 是 [obs_ext; z] 拼接的，只取前 base_obs_dim 维
        obs_ext = self.buffer.obs.reshape(-1, self.obs_dim)       # [N, base+latent]
        obs_only = obs_ext[:, :self.base_obs_dim]                 # [N, base_obs_dim]
        disc_obs_ref = self._disc_obs_ref_buf[:obs_only.shape[0]] # [N, disc_obs_dim]

        n = obs_only.shape[0]

        for _ in range(self.ase_cfg.prior_epochs):
            idx = torch.randperm(n, device=self.device)
            for start in range(0, n, self.ase_cfg.disc_mini_batch_size):
                end = min(start + self.ase_cfg.disc_mini_batch_size, n)
                obs_batch  = obs_only[idx[start:end]]
                disc_batch = disc_obs_ref[idx[start:end]]

                # Encoder 后验采样 z（重参数化，梯度通过 z 传到 encoder；
                # prior loss 对 prior 参数求梯度，encoder 参数 detach）
                disc_batch_norm = self.ase_model.disc_obs_norm.normalize(disc_batch)
                with torch.no_grad():
                    z_mean_enc, z_log_std_enc = self.ase_model.encode(disc_batch_norm)
                dist_enc = DiagGaussian(z_mean_enc, z_log_std_enc)
                z_samples = dist_enc.sample()   # [B, latent_dim]

                # Prior 对 z_samples 的 log prob（让 prior 尽量能"解释"这些 z）
                z_mean_prior, z_log_std_prior = self.ase_model.compute_prior(obs_batch)
                dist_prior = DiagGaussian(z_mean_prior, z_log_std_prior)
                prior_log_prob = dist_prior.log_prob(z_samples)  # [B]

                # 最大化 log prob → 最小化负 log prob
                prior_loss = self.ase_cfg.prior_kl_coef * (-prior_log_prob.mean())

                self.prior_optimizer.zero_grad()
                prior_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.ase_model.prior.parameters(), self.ase_cfg.max_grad_norm
                )
                self.prior_optimizer.step()

                total_prior_loss += prior_loss.item()
                num_updates += 1

        n_up = max(num_updates, 1)
        return {"loss/prior": total_prior_loss / n_up}

    # ------------------------------------------------------------------
    # Checkpoint（覆盖：增加 encoder + prior optimizer）
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        torch.save({
            "model":            self.model.state_dict(),
            "obs_norm":         self.obs_norm.state_dict() if self.obs_norm else None,
            "optimizer":        self.optimizer.state_dict(),
            "disc_optimizer":   self.disc_optimizer.state_dict(),
            "encoder_optimizer":self.encoder_optimizer.state_dict(),
            "prior_optimizer":  self.prior_optimizer.state_dict(),
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        if self.obs_norm and ckpt["obs_norm"] is not None:
            self.obs_norm.load_state_dict(ckpt["obs_norm"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.disc_optimizer.load_state_dict(ckpt["disc_optimizer"])
        self.encoder_optimizer.load_state_dict(ckpt["encoder_optimizer"])
        self.prior_optimizer.load_state_dict(ckpt["prior_optimizer"])
