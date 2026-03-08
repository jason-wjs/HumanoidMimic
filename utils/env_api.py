"""Helpers for adapting mjlab vec-env outputs to HumanoidMimic training code.

当前多个模块都需要理解同一件事：
- observation 容器里 actor 观测在哪
- env.step() 的 terminated/truncated 如何合并成单个 done 标志

把这些轻量 helper 集中后，后续切 ASE 或调整 env API 时，只需要改一处。
"""

from __future__ import annotations

from typing import Any

import torch


def extract_actor_obs(obs: Any) -> torch.Tensor:
    """Return the actor observation tensor from an env observation container."""
    if isinstance(obs, dict):
        return obs["actor"]
    if torch.is_tensor(obs):
        return obs
    raise TypeError(f"Expected dict or tensor observation, got: {type(obs)!r}")


def merge_done_flags(terminated: torch.Tensor, truncated: torch.Tensor) -> torch.Tensor:
    """Merge gymnasium-style terminated/truncated flags into a single float done tensor."""
    return (terminated | truncated).to(torch.float32)


def extract_done_from_step(step_out: Any) -> torch.Tensor:
    """Read a standard 5-tuple env.step output and return merged done flags."""
    if not isinstance(step_out, tuple) or len(step_out) != 5:
        raise TypeError(f"Expected env.step() to return 5 values, got: {type(step_out)!r}")
    _, _, terminated, truncated, _ = step_out
    if not torch.is_tensor(terminated) or not torch.is_tensor(truncated):
        raise TypeError("Expected terminated/truncated to be torch.Tensor")
    return merge_done_flags(terminated, truncated)


__all__ = [
    "extract_actor_obs",
    "extract_done_from_step",
    "merge_done_flags",
]