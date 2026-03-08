"""Minimal evaluation runner for HumanoidMimic agents.

当前先提供一个无 checkpoint 依赖的最小评估入口：
- 构建实验
- reset env
- 运行若干 deterministic policy steps
- 汇总平均 reward / done 比例 / 观测输出

后续可以在这个脚本上继续补 checkpoint 加载、轨迹导出、可视化与视频录制。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from learning.builders import ExperimentBuilderCfg, build_experiment
from utils.checkpoints import make_run_dir
from utils.configs import load_experiment_script_config, override_script_config
from utils.env_api import extract_actor_obs, extract_done_from_step
from utils.run_logs import append_jsonl, write_yaml


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a minimal deterministic evaluation for HumanoidMimic")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--algo", choices=("deepmimic", "beyondmimic", "amp", "ase"), default=None)
    parser.add_argument("--motion-file", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--episode-length-s", type=float, default=None)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("logs/eval"))
    return parser


def _load_builder_cfg(args: argparse.Namespace) -> ExperimentBuilderCfg:
    if args.config is not None:
        script_cfg = load_experiment_script_config(args.config)
        script_cfg = override_script_config(
            script_cfg,
            algo=args.algo,
            motion_file=args.motion_file,
            device=args.device,
            num_envs=args.num_envs,
            episode_length_s=args.episode_length_s,
        )
        return script_cfg.builder

    if args.algo is None or args.motion_file is None:
        raise ValueError("Either provide --config, or provide both --algo and --motion-file.")

    return ExperimentBuilderCfg(
        algo=args.algo,
        motion_file=args.motion_file,
        device=args.device or "cpu",
        num_envs=args.num_envs or 1,
        episode_length_s=args.episode_length_s or 10.0,
    )


def _act_deterministic(bundle, actor_obs: torch.Tensor) -> torch.Tensor:
    device_obs = actor_obs.to(bundle.agent.device)
    with torch.no_grad():
        if bundle.algo == "ase":
            obs_in = device_obs
            if bundle.agent.obs_norm is not None:
                obs_in = bundle.agent.obs_norm.normalize(obs_in)
            z = bundle.model.sample_prior(obs_in)
            return bundle.model.act_inference(torch.cat([obs_in, z], dim=-1))

        if bundle.agent.obs_norm is not None:
            device_obs = bundle.agent.obs_norm.normalize(device_obs)
        return bundle.model.act_inference(device_obs)


def main() -> None:
    args = build_argparser().parse_args()
    builder_cfg = _load_builder_cfg(args)
    bundle = build_experiment(builder_cfg)
    run_dir = make_run_dir(args.output_dir, bundle.algo)

    if args.checkpoint is not None:
        bundle.agent.load(str(args.checkpoint))

    obs, extras = bundle.env.reset()
    actor_obs = extract_actor_obs(obs)
    reward_means: list[float] = []
    done_fracs: list[float] = []

    print(f"algo={bundle.algo}")
    print(f"device={bundle.agent.device}")
    print(f"num_envs={bundle.env.num_envs}")
    print(f"eval_steps={args.steps}")
    print(f"run_dir={run_dir}")
    print(f"checkpoint={args.checkpoint.resolve() if args.checkpoint is not None else None}")
    print(f"initial_actor_obs_shape={tuple(actor_obs.shape)}")
    print(f"initial_extras_keys={tuple(extras.keys())}")

    for step in range(args.steps):
        action = _act_deterministic(bundle, actor_obs)
        step_out = bundle.env.step(action)
        next_obs, rewards, terminated, truncated, extras = step_out
        done = extract_done_from_step(step_out)

        reward_mean = rewards.float().mean().item()
        done_frac = done.mean().item()
        reward_means.append(reward_mean)
        done_fracs.append(done_frac)
        actor_obs = extract_actor_obs(next_obs)

        print(
            f"step={step} reward_mean={reward_mean:.6f} done_frac={done_frac:.6f} "
            f"extras_keys={tuple(extras.keys())}"
        )

        append_jsonl(
            run_dir / "eval_metrics.jsonl",
            {
                "step": step,
                "reward_mean": reward_mean,
                "done_frac": done_frac,
                "extras_keys": list(extras.keys()),
            },
        )

    final_reward_mean = sum(reward_means) / max(len(reward_means), 1)
    final_done_frac = sum(done_fracs) / max(len(done_fracs), 1)
    write_yaml(
        run_dir / "eval_summary.yaml",
        {
            "status": "passed",
            "algo": bundle.algo,
            "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint is not None else None,
            "run_dir": str(run_dir),
            "steps": args.steps,
            "reward_mean": final_reward_mean,
            "done_frac": final_done_frac,
        },
    )
    print(f"summary/reward_mean={final_reward_mean:.6f}")
    print(f"summary/done_frac={final_done_frac:.6f}")
    print("agent eval smoke passed")


if __name__ == "__main__":
    main()