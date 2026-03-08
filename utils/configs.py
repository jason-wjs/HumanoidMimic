"""Helpers for lightweight experiment YAML configs.

当前阶段不做完整 registry / Hydra 系统，先提供一层最小能力：
- 从 YAML 读取 DeepMimic / BeyondMimic experiment 配置
- 构造成 `ExperimentBuilderCfg` 与训练脚本需要的参数
- 允许 CLI 对少量关键字段做覆盖
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from learning.agents import AMPCfg, ASECfg, PPOCfg
from learning.builders import AlgoName, ExperimentBuilderCfg
from learning.models import AMPModelCfg, ASEModelCfg, ActorCriticCfg


@dataclass
class TrainScriptCfg:
    """Training-runner specific parameters outside the builder bundle."""

    iterations: int = 1


@dataclass
class ExperimentScriptConfig:
    """Combined config consumed by `scripts/train_agent.py` and `scripts/eval_agent.py`."""

    builder: ExperimentBuilderCfg
    train: TrainScriptCfg


def _read_yaml(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path).expanduser().resolve()
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected top-level mapping in config: {cfg_path}")
    return data


def _validate_algo(data: dict[str, Any]) -> AlgoName:
    algo = data.get("algo")
    if algo not in ("deepmimic", "beyondmimic", "amp", "ase"):
        raise ValueError(f"Unsupported or missing algo in config: {algo!r}")
    return algo


def _require_motion_file(data: dict[str, Any]) -> str:
    motion_file = data.get("motion_file")
    if not motion_file:
        raise ValueError("Config must provide 'motion_file'.")
    return str(motion_file)


def _extract_common_builder_kwargs(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "device": str(data.get("device", "cpu")),
        "num_envs": int(data.get("num_envs", 1)),
        "episode_length_s": float(data.get("episode_length_s", 10.0)),
        "render_mode": data.get("render_mode"),
    }


def _build_actor_critic_cfg(data: dict[str, Any]) -> ActorCriticCfg:
    return ActorCriticCfg(
        actor_hidden_dims=list(data.get("actor_hidden_dims", [512, 256, 128])),
        critic_hidden_dims=list(data.get("critic_hidden_dims", [512, 256, 128])),
        activation=str(data.get("activation", "elu")),
        init_noise_std=float(data.get("init_noise_std", 1.0)),
    )


def _build_ppo_cfg(data: dict[str, Any]) -> PPOCfg:
    return PPOCfg(
        n_steps=int(data.get("n_steps", 24)),
        n_epochs=int(data.get("n_epochs", 5)),
        mini_batch_size=int(data.get("mini_batch_size", 4096)),
        lr=float(data.get("lr", 1e-4)),
        clip_param=float(data.get("clip_param", 0.2)),
        value_loss_coef=float(data.get("value_loss_coef", 1.0)),
        entropy_coef=float(data.get("entropy_coef", 0.001)),
        max_grad_norm=float(data.get("max_grad_norm", 1.0)),
        use_clipped_value_loss=bool(data.get("use_clipped_value_loss", True)),
        normalize_obs=bool(data.get("normalize_obs", True)),
        gamma=float(data.get("gamma", 0.99)),
        lam=float(data.get("lam", 0.95)),
    )


def _build_amp_agent_cfg(data: dict[str, Any]) -> AMPCfg:
    return AMPCfg(
        n_steps=int(data.get("n_steps", 24)),
        n_epochs=int(data.get("n_epochs", 5)),
        mini_batch_size=int(data.get("mini_batch_size", 4096)),
        lr=float(data.get("lr", 1e-4)),
        clip_param=float(data.get("clip_param", 0.2)),
        value_loss_coef=float(data.get("value_loss_coef", 1.0)),
        entropy_coef=float(data.get("entropy_coef", 0.001)),
        max_grad_norm=float(data.get("max_grad_norm", 1.0)),
        use_clipped_value_loss=bool(data.get("use_clipped_value_loss", True)),
        normalize_obs=bool(data.get("normalize_obs", True)),
        gamma=float(data.get("gamma", 0.99)),
        lam=float(data.get("lam", 0.95)),
        disc_lr=float(data.get("disc_lr", 1e-4)),
        disc_epochs=int(data.get("disc_epochs", 1)),
        disc_mini_batch_size=int(data.get("disc_mini_batch_size", 512)),
        grad_pen_coef=float(data.get("grad_pen_coef", 5.0)),
        task_rew_coef=float(data.get("task_rew_coef", 0.5)),
        style_rew_coef=float(data.get("style_rew_coef", 0.5)),
    )


def _build_ase_agent_cfg(data: dict[str, Any]) -> ASECfg:
    return ASECfg(
        n_steps=int(data.get("n_steps", 24)),
        n_epochs=int(data.get("n_epochs", 5)),
        mini_batch_size=int(data.get("mini_batch_size", 4096)),
        lr=float(data.get("lr", 1e-4)),
        clip_param=float(data.get("clip_param", 0.2)),
        value_loss_coef=float(data.get("value_loss_coef", 1.0)),
        entropy_coef=float(data.get("entropy_coef", 0.001)),
        max_grad_norm=float(data.get("max_grad_norm", 1.0)),
        use_clipped_value_loss=bool(data.get("use_clipped_value_loss", True)),
        normalize_obs=bool(data.get("normalize_obs", True)),
        gamma=float(data.get("gamma", 0.99)),
        lam=float(data.get("lam", 0.95)),
        disc_lr=float(data.get("disc_lr", 1e-4)),
        disc_epochs=int(data.get("disc_epochs", 1)),
        disc_mini_batch_size=int(data.get("disc_mini_batch_size", 512)),
        grad_pen_coef=float(data.get("grad_pen_coef", 5.0)),
        task_rew_coef=float(data.get("task_rew_coef", 0.5)),
        style_rew_coef=float(data.get("style_rew_coef", 0.5)),
        enc_lr=float(data.get("enc_lr", 1e-4)),
        prior_lr=float(data.get("prior_lr", 1e-4)),
        enc_epochs=int(data.get("enc_epochs", 1)),
        prior_epochs=int(data.get("prior_epochs", 1)),
        enc_coef=float(data.get("enc_coef", 5.0)),
        div_coef=float(data.get("div_coef", 0.1)),
        prior_kl_coef=float(data.get("prior_kl_coef", 1.0)),
    )


def _build_amp_model_cfg(data: dict[str, Any]) -> AMPModelCfg:
    return AMPModelCfg(
        actor_hidden_dims=list(data.get("actor_hidden_dims", [512, 256, 128])),
        critic_hidden_dims=list(data.get("critic_hidden_dims", [512, 256, 128])),
        activation=str(data.get("activation", "elu")),
        init_noise_std=float(data.get("init_noise_std", 1.0)),
        disc_hidden_dims=list(data.get("disc_hidden_dims", [1024, 512])),
        disc_obs_dim=int(data.get("disc_obs_dim", 146)),
    )


def _build_ase_model_cfg(data: dict[str, Any]) -> ASEModelCfg:
    return ASEModelCfg(
        actor_hidden_dims=list(data.get("actor_hidden_dims", [512, 256, 128])),
        critic_hidden_dims=list(data.get("critic_hidden_dims", [512, 256, 128])),
        activation=str(data.get("activation", "elu")),
        init_noise_std=float(data.get("init_noise_std", 1.0)),
        disc_hidden_dims=list(data.get("disc_hidden_dims", [1024, 512])),
        disc_obs_dim=int(data.get("disc_obs_dim", 146)),
        latent_dim=int(data.get("latent_dim", 64)),
        encoder_hidden_dims=list(data.get("encoder_hidden_dims", [1024, 512])),
        prior_hidden_dims=list(data.get("prior_hidden_dims", [512, 256])),
        enc_coef=float(data.get("enc_coef", 5.0)),
        div_coef=float(data.get("div_coef", 0.1)),
    )


def _build_learning_cfgs(
    algo: AlgoName,
    *,
    actor_critic_data: dict[str, Any],
    ppo_data: dict[str, Any],
    amp_model_data: dict[str, Any],
) -> dict[str, Any]:
    if algo == "amp":
        ppo_cfg = _build_amp_agent_cfg(ppo_data)
    elif algo == "ase":
        ppo_cfg = _build_ase_agent_cfg(ppo_data)
    else:
        ppo_cfg = _build_ppo_cfg(ppo_data)

    ase_model_data = amp_model_data.get("ase_model", {}) if isinstance(amp_model_data, dict) and "ase_model" in amp_model_data else {}
    return {
        "actor_critic": _build_actor_critic_cfg(actor_critic_data),
        "ppo": ppo_cfg,
        "amp": _build_amp_model_cfg(amp_model_data),
        "ase": _build_ase_model_cfg(ase_model_data or amp_model_data),
    }


def _build_experiment_builder_cfg(data: dict[str, Any]) -> ExperimentBuilderCfg:
    algo = _validate_algo(data)
    motion_file = _require_motion_file(data)
    actor_critic_data = data.get("actor_critic", {})
    ppo_data = data.get("ppo", {})
    amp_model_data = data.get("amp_model", {})
    if algo == "ase":
        amp_model_data = data.get("ase_model", {})

    builder_kwargs = {
        "algo": algo,
        "motion_file": motion_file,
        **_extract_common_builder_kwargs(data),
        **_build_learning_cfgs(
            algo,
            actor_critic_data=actor_critic_data,
            ppo_data=ppo_data,
            amp_model_data=amp_model_data,
        ),
    }
    return ExperimentBuilderCfg(**builder_kwargs)


def load_experiment_script_config(path: str | Path) -> ExperimentScriptConfig:
    data = _read_yaml(path)
    train_data = data.get("train", {})

    builder = _build_experiment_builder_cfg(data)
    train = TrainScriptCfg(iterations=int(train_data.get("iterations", 1)))
    return ExperimentScriptConfig(builder=builder, train=train)


def override_script_config(
    config: ExperimentScriptConfig,
    *,
    algo: AlgoName | None = None,
    motion_file: str | Path | None = None,
    device: str | None = None,
    num_envs: int | None = None,
    episode_length_s: float | None = None,
    rollout_steps: int | None = None,
    mini_batch_size: int | None = None,
    epochs: int | None = None,
    iterations: int | None = None,
) -> ExperimentScriptConfig:
    builder = config.builder
    train = config.train

    if algo is not None:
        builder.algo = algo
    if motion_file is not None:
        builder.motion_file = motion_file
    if device is not None:
        builder.device = device
    if num_envs is not None:
        builder.num_envs = num_envs
    if episode_length_s is not None:
        builder.episode_length_s = episode_length_s
    if rollout_steps is not None:
        builder.ppo.n_steps = rollout_steps
    if mini_batch_size is not None:
        builder.ppo.mini_batch_size = mini_batch_size
    if epochs is not None:
        builder.ppo.n_epochs = epochs
    if iterations is not None:
        train.iterations = iterations

    return config


__all__ = [
    "ExperimentScriptConfig",
    "TrainScriptCfg",
    "load_experiment_script_config",
    "override_script_config",
]