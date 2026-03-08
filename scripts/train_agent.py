"""Minimal training runner for HumanoidMimic.

当前目标不是完整实验平台，而是把统一构建入口推进到最小训练闭环：
- build_experiment(...)
- env.reset()
- rollout 收集
- update 一次或数次
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from learning.builders import ExperimentBuilderCfg, build_experiment
from utils.checkpoints import checkpoint_path, make_run_dir, save_yaml_snapshot, serialize_builder_cfg
from utils.configs import load_experiment_script_config, override_script_config
from utils.env_api import extract_actor_obs, extract_done_from_step
from utils.run_logs import append_jsonl, write_yaml


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a minimal training smoke for HumanoidMimic")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--algo", choices=("deepmimic", "beyondmimic", "amp", "ase"), default=None)
    parser.add_argument("--motion-file", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--episode-length-s", type=float, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--mini-batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("logs"))
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--save-final", action="store_true")
    return parser


def main() -> None:
    args = build_argparser().parse_args()

    if args.config is not None:
        script_cfg = load_experiment_script_config(args.config)
        script_cfg = override_script_config(
            script_cfg,
            algo=args.algo,
            motion_file=args.motion_file,
            device=args.device,
            num_envs=args.num_envs,
            episode_length_s=args.episode_length_s,
            rollout_steps=args.rollout_steps,
            mini_batch_size=args.mini_batch_size,
            epochs=args.epochs,
            iterations=args.iterations,
        )
        builder_cfg = script_cfg.builder
        iterations = script_cfg.train.iterations
    else:
        if args.algo is None or args.motion_file is None:
            raise ValueError("Either provide --config, or provide both --algo and --motion-file.")
        builder_cfg = ExperimentBuilderCfg(
            algo=args.algo,
            motion_file=args.motion_file,
            device=args.device or "cpu",
            num_envs=args.num_envs or 1,
            episode_length_s=args.episode_length_s or 10.0,
        )
        if args.rollout_steps is not None:
            builder_cfg.ppo.n_steps = args.rollout_steps
        if args.mini_batch_size is not None:
            builder_cfg.ppo.mini_batch_size = args.mini_batch_size
        if args.epochs is not None:
            builder_cfg.ppo.n_epochs = args.epochs
        iterations = args.iterations or 1

    bundle = build_experiment(builder_cfg)
    run_dir = make_run_dir(args.output_dir, bundle.algo)
    save_yaml_snapshot(run_dir / "builder_config.yaml", serialize_builder_cfg(builder_cfg))
    write_yaml(
        run_dir / "run_summary.yaml",
        {
            "algo": bundle.algo,
            "device": str(bundle.agent.device),
            "num_envs": bundle.env.num_envs,
            "rollout_steps": bundle.agent.cfg.n_steps,
            "iterations": iterations,
        },
    )

    obs, extras = bundle.env.reset()
    actor_obs = extract_actor_obs(obs).to(bundle.agent.device)
    bundle.agent.init_obs(actor_obs)

    print(f"algo={bundle.algo}")
    print(f"device={bundle.agent.device}")
    print(f"num_envs={bundle.env.num_envs}")
    print(f"rollout_steps={bundle.agent.cfg.n_steps}")
    print(f"run_dir={run_dir}")
    print(f"initial_actor_obs_shape={tuple(actor_obs.shape)}")
    print(f"initial_extras_keys={tuple(extras.keys())}")

    for iteration in range(iterations):
        if bundle.algo in ("amp", "ase"):
            bundle.agent.collect_rollout_with_style(bundle.env, bundle.motion_lib)
        else:
            bundle.agent.collect_rollout(bundle.env)
        metrics = bundle.agent.update()

        with torch.no_grad():
            current_obs = bundle.agent._current_obs
            if bundle.algo == "ase":
                obs_in = current_obs
                if bundle.agent.obs_norm is not None:
                    obs_in = bundle.agent.obs_norm.normalize(obs_in.to(bundle.agent.device))
                z = bundle.model.sample_prior(obs_in)
                action = bundle.model.act_inference(torch.cat([obs_in, z], dim=-1))
            else:
                action = bundle.agent.get_action(current_obs)
            step_out = bundle.env.step(action)
            next_obs, rewards, terminated, truncated, extras = step_out
            done = extract_done_from_step(step_out)
            reward_mean = rewards.float().mean().item()
            done_frac = done.mean().item()
            bundle.agent.init_obs(extract_actor_obs(next_obs).to(bundle.agent.device))

        metrics_str = ", ".join(f"{k}={v:.6f}" for k, v in sorted(metrics.items()))
        print(
            f"iter={iteration} reward_mean={reward_mean:.6f} done_frac={done_frac:.6f} "
            f"extras_keys={tuple(extras.keys())} {metrics_str}"
        )

        append_jsonl(
            run_dir / "metrics.jsonl",
            {
                "iteration": iteration,
                "reward_mean": reward_mean,
                "done_frac": done_frac,
                "extras_keys": list(extras.keys()),
                **metrics,
            },
        )

        should_save = args.save_every > 0 and (iteration + 1) % args.save_every == 0
        if should_save:
            ckpt_path = checkpoint_path(run_dir, iteration + 1)
            bundle.agent.save(str(ckpt_path))
            print(f"saved_checkpoint={ckpt_path}")

    if args.save_final:
        final_ckpt_path = checkpoint_path(run_dir, "final")
        bundle.agent.save(str(final_ckpt_path))
        print(f"saved_checkpoint={final_ckpt_path}")

    write_yaml(
        run_dir / "train_result.yaml",
        {
            "status": "passed",
            "algo": bundle.algo,
            "run_dir": str(run_dir),
            "final_checkpoint": str(checkpoint_path(run_dir, "final")) if args.save_final else None,
        },
    )

    print("agent training smoke passed")


if __name__ == "__main__":
    main()