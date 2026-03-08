from __future__ import annotations

from types import SimpleNamespace

import torch

from envs.humanoid_mimic_env import HumanoidMimicEnv
from envs.runtime import DiscObsRuntimeMixin, DiscObsRuntimeCfg
from motions.motion_features import disc_obs_dim


class _MockArticulation:
    def __init__(self, num_envs: int = 2, dof_size: int = 29, num_bodies: int = 6):
        self.root_pos_w = torch.zeros(num_envs, 3)
        self.root_quat_w = torch.zeros(num_envs, 4)
        self.root_quat_w[:, 0] = 1.0
        self.root_lin_vel_w = torch.zeros(num_envs, 3)
        self.root_ang_vel_w = torch.zeros(num_envs, 3)
        self.joint_pos = torch.zeros(num_envs, dof_size)
        self.joint_vel = torch.zeros(num_envs, dof_size)
        self.body_pos_w = torch.zeros(num_envs, num_bodies, 3)
        self.body_quat_w = torch.zeros(num_envs, num_bodies, 4)
        self.body_quat_w[..., 0] = 1.0
        self.body_lin_vel_w = torch.zeros(num_envs, num_bodies, 3)
        self.body_ang_vel_w = torch.zeros(num_envs, num_bodies, 3)

    def advance(self, step: float) -> None:
        self.root_pos_w[:, 0] += step
        self.root_lin_vel_w[:, 0] = step
        self.joint_pos += step
        self.joint_vel += step * 0.5
        self.body_pos_w[:, :, 0] += step
        self.body_lin_vel_w[:, :, 0] = step


class _RuntimeOnlyEnv(DiscObsRuntimeMixin):
    def __init__(self) -> None:
        self.articulation = _MockArticulation()


class _FakeCfg(SimpleNamespace):
    requires_disc_obs: bool
    amp_disc_num_steps: int


def test_disc_obs_runtime_requires_history_update() -> None:
    env = _RuntimeOnlyEnv()
    env.setup_disc_obs_runtime(DiscObsRuntimeCfg(num_steps=2))

    try:
        env.get_disc_obs()
    except RuntimeError as exc:
        assert "disc_obs history is empty" in str(exc)
    else:
        raise AssertionError("Expected get_disc_obs() to fail before history update")


def test_disc_obs_runtime_produces_expected_shape() -> None:
    env = _RuntimeOnlyEnv()
    env.setup_disc_obs_runtime(DiscObsRuntimeCfg(num_steps=2))

    env.update_disc_obs_history()
    env.articulation.advance(0.1)
    env.update_disc_obs_history()

    disc_obs = env.get_disc_obs()
    expected_dim = disc_obs_dim(
        dof_size=env.articulation.joint_pos.shape[-1],
        num_steps=env.disc_obs_cfg.num_steps,
    )
    assert disc_obs.shape == (2, expected_dim)
    assert torch.isfinite(disc_obs).all()


def test_humanoid_mimic_env_cfg_gate_for_disc_obs_runtime() -> None:
    env = object.__new__(HumanoidMimicEnv)
    env.cfg = _FakeCfg(requires_disc_obs=True, amp_disc_num_steps=3)

    HumanoidMimicEnv._maybe_setup_disc_obs_runtime(env)

    assert env.has_disc_obs_runtime() is True
    assert env.disc_obs_cfg.num_steps == 3


def main() -> None:
    test_disc_obs_runtime_requires_history_update()
    test_disc_obs_runtime_produces_expected_shape()
    test_humanoid_mimic_env_cfg_gate_for_disc_obs_runtime()
    print("runtime smoke tests passed")


if __name__ == "__main__":
    main()
