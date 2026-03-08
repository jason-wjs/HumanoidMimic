"""Motion reference command terms for HumanoidMimic.

本文件定义两类 command term：

- `DeepMimicRefCommand`
    用于 DeepMimic / AMP / ASE 的参考帧跟踪。
    维护 `(motion_id, phase)`，每步查询 `MotionLib` 得到 `ref_frame`。

- `MotionRefCommand`
    用于 BeyondMimic 的 reference + robot cache。
    除了维护参考帧，还负责把机器人当前 articulation 状态整理成：
      - anchor 全局 pose
      - body 相对 pose
      - body 全局速度
    这样 rewards.py / observations.py 只做“比较”，不再做几何变换。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from mjlab.managers import CommandTerm, CommandTermCfg  # type: ignore[import]

from motions.motion import LoopMode
from motions.motion_lib import MotionFrame, MotionLib
from utils.quat_math import quat_conjugate, quat_mul, quat_rotate_vec

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRLEnv


@dataclass
class DeepMimicRefCommandCfg(CommandTermCfg):
    """DeepMimicRefCommand 的配置。"""

    resampling_time_range: tuple = field(default=(0.0, 0.0))
    motion_lib: MotionLib | None = field(default=None)
    resample_on_clip_end: bool = field(default=True)
    random_start_phase: bool = field(default=True)

    def build(self, env: "ManagerBasedRLEnv") -> "DeepMimicRefCommand":
        return DeepMimicRefCommand(self, env)


class DeepMimicRefCommand(CommandTerm):
    """DeepMimic 参考运动 command。"""

    cfg: DeepMimicRefCommandCfg

    def __init__(self, cfg: DeepMimicRefCommandCfg, env: "ManagerBasedRLEnv") -> None:
        super().__init__(cfg, env)

        if cfg.motion_lib is None:
            raise ValueError("DeepMimicRefCommandCfg.motion_lib must be set before constructing env.")

        self._motion_lib = cfg.motion_lib
        self._num_envs = env.num_envs
        self._device = env.device
        dt = getattr(env, "step_dt", None) or getattr(env, "dt", 1.0 / 50.0)
        self._dt = float(dt)

        self.motion_ids = torch.zeros(self._num_envs, dtype=torch.long, device=self._device)
        self.motion_phase = torch.zeros(self._num_envs, dtype=torch.float32, device=self._device)
        self.ref_frame: MotionFrame | None = None

        self._resample_command(torch.arange(self._num_envs, device=self._device))

    def _resample_command(self, env_ids: Tensor) -> None:
        n = len(env_ids)
        new_ids = self._motion_lib.sample_motions(n)
        if self.cfg.random_start_phase:
            new_phase = self._motion_lib.sample_time(new_ids)
        else:
            new_phase = torch.zeros(n, dtype=torch.float32, device=self._device)

        self.motion_ids[env_ids] = new_ids
        self.motion_phase[env_ids] = new_phase

    def _update_command(self) -> None:
        self.motion_phase += self._dt

        loop_modes = self._motion_lib.get_motion_loop_mode(self.motion_ids)
        durations = self._motion_lib.get_motion_length(self.motion_ids)

        is_wrap = loop_modes == LoopMode.WRAP.value
        is_clamp = loop_modes == LoopMode.CLAMP.value

        self.motion_phase = torch.where(
            is_wrap,
            self.motion_phase % durations,
            self.motion_phase,
        )

        over_mask = is_clamp & (self.motion_phase >= durations)
        self.motion_phase = torch.min(self.motion_phase, durations)

        if self.cfg.resample_on_clip_end:
            over_ids = over_mask.nonzero(as_tuple=False).squeeze(-1)
            if len(over_ids) > 0:
                self._resample_command(over_ids)

        self.ref_frame = self._motion_lib.calc_motion_frame(self.motion_ids, self.motion_phase)

    @property
    def command(self) -> Tensor:
        if self.ref_frame is None:
            return torch.zeros(self._num_envs, self._motion_lib.dof_size, device=self._device)
        return self.ref_frame.joint_pos

    def _update_metrics(self) -> None:
        pass

    def get_ref_frame(self) -> MotionFrame:
        if self.ref_frame is None:
            self.ref_frame = self._motion_lib.calc_motion_frame(self.motion_ids, self.motion_phase)
        return self.ref_frame


@dataclass
class MotionRefCommandCfg(CommandTermCfg):
    """BeyondMimic MotionRefCommand 的配置。"""

    resampling_time_range: tuple = field(default=(0.0, 0.0))
    motion_lib: MotionLib | None = field(default=None)
    anchor_body_name: str = field(default="pelvis")

    num_phase_bins: int = field(default=20)
    phase_ema_alpha: float = field(default=0.1)
    phase_sampling_temperature: float = field(default=1.0)

    init_root_pos_noise: float = field(default=0.05)
    init_root_rot_noise: float = field(default=0.1)
    init_joint_pos_noise: float = field(default=0.1)

    resample_on_clip_end: bool = field(default=True)

    def build(self, env: "ManagerBasedRLEnv") -> "MotionRefCommand":
        return MotionRefCommand(self, env)


class MotionRefCommand(CommandTerm):
    """BeyondMimic 参考运动 + 机器人当前状态缓存层。"""

    cfg: MotionRefCommandCfg

    def __init__(self, cfg: MotionRefCommandCfg, env: "ManagerBasedRLEnv") -> None:
        super().__init__(cfg, env)

        if cfg.motion_lib is None:
            raise ValueError("MotionRefCommandCfg.motion_lib must be set.")

        self._motion_lib = cfg.motion_lib
        self._num_envs = env.num_envs
        self._device = env.device
        dt = getattr(env, "step_dt", None) or getattr(env, "dt", 1.0 / 50.0)
        self._dt = float(dt)

        self._anchor_idx = self._motion_lib.body_index(cfg.anchor_body_name)

        D = self._motion_lib.dof_size
        B = self._motion_lib.num_bodies

        self.motion_ids = torch.zeros(self._num_envs, dtype=torch.long, device=self._device)
        self.motion_phase = torch.zeros(self._num_envs, dtype=torch.float32, device=self._device)
        self.ref_frame: MotionFrame | None = None

        self.ref_anchor_pos_w = torch.zeros(self._num_envs, 3, device=self._device)
        self.ref_anchor_quat_w = torch.zeros(self._num_envs, 4, device=self._device)
        self.ref_anchor_quat_w[:, 0] = 1.0

        self.ref_body_pos_rel = torch.zeros(self._num_envs, B, 3, device=self._device)
        self.ref_body_quat_rel = torch.zeros(self._num_envs, B, 4, device=self._device)
        self.ref_body_quat_rel[:, :, 0] = 1.0
        self.ref_body_lin_vel_w = torch.zeros(self._num_envs, B, 3, device=self._device)
        self.ref_body_ang_vel_w = torch.zeros(self._num_envs, B, 3, device=self._device)

        self.robot_anchor_pos_w = torch.zeros(self._num_envs, 3, device=self._device)
        self.robot_anchor_quat_w = torch.zeros(self._num_envs, 4, device=self._device)
        self.robot_anchor_quat_w[:, 0] = 1.0

        self.robot_body_pos_w = torch.zeros(self._num_envs, B, 3, device=self._device)
        self.robot_body_quat_w = torch.zeros(self._num_envs, B, 4, device=self._device)
        self.robot_body_quat_w[:, :, 0] = 1.0
        self.robot_body_pos_rel = torch.zeros(self._num_envs, B, 3, device=self._device)
        self.robot_body_quat_rel = torch.zeros(self._num_envs, B, 4, device=self._device)
        self.robot_body_quat_rel[:, :, 0] = 1.0
        self.robot_body_lin_vel_w = torch.zeros(self._num_envs, B, 3, device=self._device)
        self.robot_body_ang_vel_w = torch.zeros(self._num_envs, B, 3, device=self._device)

        self._bin_failed_count = torch.ones(
            self._motion_lib.num_motions, cfg.num_phase_bins,
            dtype=torch.float32, device=self._device,
        )

        self.init_noise_applied = False
        self.init_root_pos_delta = torch.zeros(self._num_envs, 3, device=self._device)
        self.init_root_rot_delta = torch.zeros(self._num_envs, 4, device=self._device)
        self.init_root_rot_delta[:, 0] = 1.0
        self.init_joint_pos_delta = torch.zeros(self._num_envs, D, device=self._device)

        self._resample_command(torch.arange(self._num_envs, device=self._device))

    def _resample_command(self, env_ids: Tensor) -> None:
        n = len(env_ids)
        cfg = self.cfg

        new_ids = self._motion_lib.sample_motions(n)
        bin_counts = self._bin_failed_count[new_ids]
        temperature = max(cfg.phase_sampling_temperature, 1e-6)
        bin_probs = torch.softmax(bin_counts / temperature, dim=-1)
        bin_ids = torch.multinomial(bin_probs, num_samples=1).squeeze(-1)

        durations = self._motion_lib.get_motion_length(new_ids)
        bin_width = durations / cfg.num_phase_bins
        bin_offset = torch.rand(n, device=self._device) * bin_width
        new_phase = bin_ids.float() * bin_width + bin_offset
        new_phase = torch.min(new_phase.clamp(min=0.0), durations - 1e-4)

        self.motion_ids[env_ids] = new_ids
        self.motion_phase[env_ids] = new_phase

        pos_noise = (torch.rand(n, 3, device=self._device) * 2 - 1) * cfg.init_root_pos_noise
        self.init_root_pos_delta[env_ids] = pos_noise

        angle = (torch.rand(n, device=self._device) * 2 - 1) * cfg.init_root_rot_noise
        axis = torch.nn.functional.normalize(torch.randn(n, 3, device=self._device), dim=-1)
        half_angle = angle * 0.5
        w = torch.cos(half_angle)
        xyz = axis * torch.sin(half_angle).unsqueeze(-1)
        self.init_root_rot_delta[env_ids] = torch.cat([w.unsqueeze(-1), xyz], dim=-1)

        joint_noise = (torch.rand(n, self._motion_lib.dof_size, device=self._device) * 2 - 1) * cfg.init_joint_pos_noise
        self.init_joint_pos_delta[env_ids] = joint_noise
        self.init_noise_applied = False

    def _update_command(self) -> None:
        self.motion_phase += self._dt

        loop_modes = self._motion_lib.get_motion_loop_mode(self.motion_ids)
        durations = self._motion_lib.get_motion_length(self.motion_ids)

        is_wrap = loop_modes == LoopMode.WRAP.value
        is_clamp = loop_modes == LoopMode.CLAMP.value

        self.motion_phase = torch.where(
            is_wrap,
            self.motion_phase % durations,
            self.motion_phase,
        )

        over_mask = is_clamp & (self.motion_phase >= durations)
        self.motion_phase = torch.min(self.motion_phase, durations)

        if self.cfg.resample_on_clip_end:
            over_ids = over_mask.nonzero(as_tuple=False).squeeze(-1)
            if len(over_ids) > 0:
                self._resample_command(over_ids)

        self.ref_frame = self._motion_lib.calc_motion_frame(self.motion_ids, self.motion_phase)
        self._update_reference_cache()
        self._update_robot_cache()

    def _update_reference_cache(self) -> None:
        assert self.ref_frame is not None

        a_pos = self.ref_frame.body_pos_w[:, self._anchor_idx, :]
        a_quat = self.ref_frame.body_quat_w[:, self._anchor_idx, :]

        self.ref_anchor_pos_w = a_pos
        self.ref_anchor_quat_w = a_quat

        body_pos_w = self.ref_frame.body_pos_w
        body_quat_w = self.ref_frame.body_quat_w

        delta_pos = body_pos_w - a_pos.unsqueeze(1)
        a_quat_conj = quat_conjugate(a_quat)
        a_quat_conj_exp = a_quat_conj.unsqueeze(1).expand(-1, body_pos_w.shape[1], -1)

        self.ref_body_pos_rel = quat_rotate_vec(a_quat_conj_exp, delta_pos)
        self.ref_body_quat_rel = quat_mul(a_quat_conj_exp, body_quat_w)
        self.ref_body_lin_vel_w = self.ref_frame.body_lin_vel_w
        self.ref_body_ang_vel_w = self.ref_frame.body_ang_vel_w

    def _update_robot_cache(self) -> None:
        articulation = self._env.articulation

        robot_body_pos_w = articulation.body_pos_w
        robot_body_quat_w = articulation.body_quat_w

        self.robot_body_pos_w = robot_body_pos_w
        self.robot_body_quat_w = robot_body_quat_w

        robot_anchor_pos = robot_body_pos_w[:, self._anchor_idx, :]
        robot_anchor_quat = robot_body_quat_w[:, self._anchor_idx, :]

        self.robot_anchor_pos_w = robot_anchor_pos
        self.robot_anchor_quat_w = robot_anchor_quat

        delta_pos = robot_body_pos_w - robot_anchor_pos.unsqueeze(1)
        anchor_conj = quat_conjugate(robot_anchor_quat)
        anchor_conj_exp = anchor_conj.unsqueeze(1).expand(-1, robot_body_pos_w.shape[1], -1)

        self.robot_body_pos_rel = quat_rotate_vec(anchor_conj_exp, delta_pos)
        self.robot_body_quat_rel = quat_mul(anchor_conj_exp, robot_body_quat_w)
        self.robot_body_lin_vel_w = articulation.body_lin_vel_w
        self.robot_body_ang_vel_w = articulation.body_ang_vel_w

    def record_episode_end(self, env_ids: Tensor, early_termination: Tensor) -> None:
        if len(env_ids) == 0:
            return

        alpha = self.cfg.phase_ema_alpha
        n_bins = self.cfg.num_phase_bins

        ids = self.motion_ids[env_ids]
        phases = self.motion_phase[env_ids]
        durs = self._motion_lib.get_motion_length(ids)

        bin_frac = (phases / durs.clamp(min=1e-6)).clamp(0.0, 1.0 - 1e-6)
        bin_ids = (bin_frac * n_bins).long()
        fail = early_termination.float()

        for k in range(len(env_ids)):
            c_id = ids[k].item()
            b_id = bin_ids[k].item()
            old = self._bin_failed_count[c_id, b_id]
            self._bin_failed_count[c_id, b_id] = (1 - alpha) * old + alpha * fail[k]

    @property
    def command(self) -> Tensor:
        return torch.cat([self.ref_anchor_pos_w, self.ref_anchor_quat_w], dim=-1)

    def _update_metrics(self) -> None:
        pass

    def get_ref_frame(self) -> MotionFrame:
        if self.ref_frame is None:
            self.ref_frame = self._motion_lib.calc_motion_frame(self.motion_ids, self.motion_phase)
            self._update_reference_cache()
            self._update_robot_cache()
        return self.ref_frame


__all__ = [
    "DeepMimicRefCommandCfg",
    "DeepMimicRefCommand",
    "MotionRefCommandCfg",
    "MotionRefCommand",
]
