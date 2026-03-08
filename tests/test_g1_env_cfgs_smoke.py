from __future__ import annotations

import torch

from envs.g1_env_cfgs import (
    make_g1_beyondmimic_env_cfg,
    make_g1_deepmimic_env_cfg,
)


class _FakeMotionLib:
    def __init__(self, *, dof_size: int = 29, num_bodies: int = 14) -> None:
        self._device = "cpu"
        self._dof_size = dof_size
        self._num_bodies = num_bodies
        self._body_names = [f"body_{i}" for i in range(num_bodies)]

    @property
    def dof_size(self) -> int:
        return self._dof_size

    @property
    def num_bodies(self) -> int:
        return self._num_bodies

    @property
    def body_names(self) -> list[str]:
        return self._body_names

    def sample_motions(self, n: int) -> torch.Tensor:
        return torch.zeros(n, dtype=torch.long)

    def sample_time(self, motion_ids: torch.Tensor, truncate_time: float | None = None) -> torch.Tensor:
        return torch.zeros_like(motion_ids, dtype=torch.float32)

    def get_motion_length(self, motion_ids: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(motion_ids, dtype=torch.float32)

    def calc_motion_frame(self, motion_ids: torch.Tensor, motion_times: torch.Tensor):
        raise RuntimeError("Not needed for config-only smoke test")


def test_make_g1_deepmimic_env_cfg() -> None:
    motion_lib = _FakeMotionLib()
    cfg = make_g1_deepmimic_env_cfg(motion_lib)

    assert "robot" in cfg.scene.entities
    assert cfg.scene.terrain is not None
    assert "joint_pos" in cfg.actions
    assert "motion_ref" in cfg.commands
    assert "pose" in cfg.rewards
    assert "clip_end" in cfg.terminations
    assert cfg.viewer.body_name == "torso_link"


def test_make_g1_beyondmimic_env_cfg() -> None:
    motion_lib = _FakeMotionLib(num_bodies=14)
    cfg = make_g1_beyondmimic_env_cfg(motion_lib)

    assert "robot" in cfg.scene.entities
    assert cfg.scene.terrain is not None
    assert "joint_pos" in cfg.actions
    assert "motion_ref" in cfg.commands
    assert "body_pos" in cfg.rewards
    assert "tracking_fail" in cfg.terminations
    assert cfg.viewer.body_name == "torso_link"


def main() -> None:
    test_make_g1_deepmimic_env_cfg()
    test_make_g1_beyondmimic_env_cfg()
    print("g1 env cfg smoke tests passed")


if __name__ == "__main__":
    main()
