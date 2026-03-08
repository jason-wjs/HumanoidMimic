"""Experiment builders for HumanoidMimic.

当前阶段先只覆盖 DeepMimic / BeyondMimic：
- 构建 motion_lib
- 构建 G1-specific env cfg
- 实例化 HumanoidMimicEnv
- 根据 env spaces 构建 ActorCritic + PPOAgent

这样就把前两种算法从“有 cfg / 有 MDP”推进到“有统一构建入口”。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from envs import HumanoidMimicEnv
from envs import make_g1_amp_env_cfg, make_g1_ase_env_cfg, make_g1_beyondmimic_env_cfg, make_g1_deepmimic_env_cfg
from learning.agents import AMPAgent, AMPCfg, ASEAgent, ASECfg, PPOAgent, PPOCfg
from learning.models import AMPModel, AMPModelCfg, ASEModel, ASEModelCfg, ActorCritic, ActorCriticCfg
from motions.motion_lib import MotionLib

AlgoName = Literal["deepmimic", "beyondmimic", "amp", "ase"]


@dataclass
class ExperimentBundle:
    algo: AlgoName
    motion_lib: MotionLib
    env_cfg: object
    env: HumanoidMimicEnv
    model: ActorCritic
    agent: PPOAgent


@dataclass
class ExperimentBuilderCfg:
    algo: AlgoName
    motion_file: str | Path
    device: str = "cpu"
    num_envs: int = 1
    episode_length_s: float = 10.0
    render_mode: str | None = None
    actor_critic: ActorCriticCfg = field(default_factory=ActorCriticCfg)
    ppo: PPOCfg = field(default_factory=PPOCfg)
    amp: AMPModelCfg = field(default_factory=AMPModelCfg)
    ase: ASEModelCfg = field(default_factory=ASEModelCfg)


def _infer_amp_disc_num_steps(cfg: ExperimentBuilderCfg) -> int:
    """Infer the AMP discriminator history length from the configured disc_obs_dim.

    当前默认 G1 + num_steps=2 时 disc_obs_dim=146，对应每步 73 维。
    这里先显式保留这层换算，避免把表达式散落在 `_build_env_cfg()` 里。
    """
    per_step_dim = 73
    return max(int(cfg.amp.disc_obs_dim // per_step_dim), 1)


def _infer_ase_disc_num_steps(cfg: ExperimentBuilderCfg) -> int:
    per_step_dim = 73
    return max(int(cfg.ase.disc_obs_dim // per_step_dim), 1)


def _build_standard_ppo_stack(
    *,
    env: HumanoidMimicEnv,
    obs_dim: int,
    act_dim: int,
    cfg: ExperimentBuilderCfg,
) -> tuple[ActorCritic, PPOAgent]:
    model = ActorCritic(obs_dim=obs_dim, act_dim=act_dim, cfg=cfg.actor_critic)
    agent = PPOAgent(
        model=model,
        obs_dim=obs_dim,
        act_dim=act_dim,
        n_envs=env.num_envs,
        cfg=cfg.ppo,
        device=cfg.device,
    )
    return model, agent


def _build_amp_stack(
    *,
    env: HumanoidMimicEnv,
    env_cfg: object,
    obs_dim: int,
    act_dim: int,
    cfg: ExperimentBuilderCfg,
) -> tuple[AMPModel, AMPAgent]:
    amp_model_cfg = AMPModelCfg(
        actor_hidden_dims=list(cfg.amp.actor_hidden_dims),
        critic_hidden_dims=list(cfg.amp.critic_hidden_dims),
        activation=cfg.amp.activation,
        init_noise_std=cfg.amp.init_noise_std,
        disc_hidden_dims=list(cfg.amp.disc_hidden_dims),
        disc_obs_dim=cfg.amp.disc_obs_dim,
    )
    if hasattr(env_cfg, "amp_disc_obs_dim"):
        amp_model_cfg.disc_obs_dim = int(env_cfg.amp_disc_obs_dim)  # type: ignore[attr-defined]

    amp_agent_cfg = AMPCfg(**cfg.ppo.__dict__)
    model = AMPModel(obs_dim=obs_dim, act_dim=act_dim, cfg=amp_model_cfg)
    agent = AMPAgent(
        model=model,
        obs_dim=obs_dim,
        act_dim=act_dim,
        n_envs=env.num_envs,
        cfg=amp_agent_cfg,
        device=cfg.device,
    )
    return model, agent


def _build_ase_stack(
    *,
    env: HumanoidMimicEnv,
    env_cfg: object,
    obs_dim: int,
    act_dim: int,
    cfg: ExperimentBuilderCfg,
) -> tuple[ASEModel, ASEAgent]:
    ase_model_cfg = ASEModelCfg(
        actor_hidden_dims=list(cfg.ase.actor_hidden_dims),
        critic_hidden_dims=list(cfg.ase.critic_hidden_dims),
        activation=cfg.ase.activation,
        init_noise_std=cfg.ase.init_noise_std,
        disc_hidden_dims=list(cfg.ase.disc_hidden_dims),
        disc_obs_dim=cfg.ase.disc_obs_dim,
        latent_dim=cfg.ase.latent_dim,
        encoder_hidden_dims=list(cfg.ase.encoder_hidden_dims),
        prior_hidden_dims=list(cfg.ase.prior_hidden_dims),
        enc_coef=cfg.ase.enc_coef,
        div_coef=cfg.ase.div_coef,
    )
    if hasattr(env_cfg, "amp_disc_obs_dim"):
        ase_model_cfg.disc_obs_dim = int(env_cfg.amp_disc_obs_dim)  # type: ignore[attr-defined]
    if hasattr(env_cfg, "ase_latent_dim"):
        ase_model_cfg.latent_dim = int(env_cfg.ase_latent_dim)  # type: ignore[attr-defined]

    ase_agent_cfg = ASECfg(**cfg.ppo.__dict__)
    model = ASEModel(obs_dim=obs_dim, act_dim=act_dim, cfg=ase_model_cfg)
    agent = ASEAgent(
        model=model,
        obs_dim=obs_dim,
        act_dim=act_dim,
        n_envs=env.num_envs,
        cfg=ase_agent_cfg,
        device=cfg.device,
    )
    return model, agent


def _build_env_cfg(cfg: ExperimentBuilderCfg, motion_lib: MotionLib):
    if cfg.algo == "deepmimic":
        env_cfg = make_g1_deepmimic_env_cfg(
            motion_lib=motion_lib,
            episode_length_s=cfg.episode_length_s,
        )
    elif cfg.algo == "beyondmimic":
        env_cfg = make_g1_beyondmimic_env_cfg(
            motion_lib=motion_lib,
            episode_length_s=cfg.episode_length_s,
        )
    elif cfg.algo == "amp":
        env_cfg = make_g1_amp_env_cfg(
            motion_lib=motion_lib,
            episode_length_s=cfg.episode_length_s,
            disc_num_steps=_infer_amp_disc_num_steps(cfg),
        )
    elif cfg.algo == "ase":
        env_cfg = make_g1_ase_env_cfg(
            motion_lib=motion_lib,
            episode_length_s=cfg.episode_length_s,
            disc_num_steps=_infer_ase_disc_num_steps(cfg),
            latent_dim=cfg.ase.latent_dim,
        )
    else:
        raise ValueError(f"Unsupported algo: {cfg.algo}")

    env_cfg.scene.num_envs = cfg.num_envs
    return env_cfg


def build_experiment(cfg: ExperimentBuilderCfg) -> ExperimentBundle:
    motion_path = Path(cfg.motion_file).expanduser().resolve()
    motion_lib = MotionLib(motion_path, device=cfg.device)
    env_cfg = _build_env_cfg(cfg, motion_lib)
    env = HumanoidMimicEnv(cfg=env_cfg, device=cfg.device, render_mode=cfg.render_mode)

    actor_obs_shape = env.single_observation_space.spaces["actor"].shape
    action_shape = env.single_action_space.shape
    obs_dim = int(actor_obs_shape[0])
    act_dim = int(action_shape[0])

    if cfg.algo == "amp":
        model, agent = _build_amp_stack(
            env=env,
            env_cfg=env_cfg,
            obs_dim=obs_dim,
            act_dim=act_dim,
            cfg=cfg,
        )
    elif cfg.algo == "ase":
        model, agent = _build_ase_stack(
            env=env,
            env_cfg=env_cfg,
            obs_dim=obs_dim,
            act_dim=act_dim,
            cfg=cfg,
        )
    else:
        model, agent = _build_standard_ppo_stack(
            env=env,
            obs_dim=obs_dim,
            act_dim=act_dim,
            cfg=cfg,
        )

    return ExperimentBundle(
        algo=cfg.algo,
        motion_lib=motion_lib,
        env_cfg=env_cfg,
        env=env,
        model=model,
        agent=agent,
    )


__all__ = [
    "AlgoName",
    "ExperimentBundle",
    "ExperimentBuilderCfg",
    "build_experiment",
]
