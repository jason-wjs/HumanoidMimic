"""Minimal build/reset smoke runner for HumanoidMimic agents.

用途：
- 读取本地 motion `.npz`
- 构建 DeepMimic / BeyondMimic / AMP / ASE 的实验对象
- 实例化 env / model / agent
- 执行一次 `env.reset()`，确认观测与动作空间接通
"""

from __future__ import annotations

import argparse
from pathlib import Path

from learning.builders import ExperimentBuilderCfg, build_experiment


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a minimal HumanoidMimic build/reset smoke test")
    parser.add_argument("--algo", choices=("deepmimic", "beyondmimic", "amp", "ase"), required=True)
    parser.add_argument("--motion-file", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--episode-length-s", type=float, default=10.0)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    bundle = build_experiment(
        ExperimentBuilderCfg(
            algo=args.algo,
            motion_file=args.motion_file,
            device=args.device,
            num_envs=args.num_envs,
            episode_length_s=args.episode_length_s,
        )
    )

    obs, extras = bundle.env.reset()
    actor_obs = obs["actor"]

    print(f"algo={bundle.algo}")
    print(f"num_envs={bundle.env.num_envs}")
    print(f"actor_obs_shape={tuple(actor_obs.shape)}")
    print(f"action_shape={bundle.env.single_action_space.shape}")
    print(f"extras_keys={tuple(extras.keys())}")
    if hasattr(bundle.env, "has_disc_obs_runtime") and bundle.env.has_disc_obs_runtime():
        disc_obs = bundle.env.get_disc_obs()
        print(f"disc_obs_shape={tuple(disc_obs.shape)}")
    print("agent debug smoke passed")


if __name__ == "__main__":
    main()