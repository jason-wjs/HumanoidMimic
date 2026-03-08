"""Multi-clip motion library backed by a single set of GPU tensors.

所有片段端对端拼接，用一次 index-gather 就能为数千个并行环境答复查询。

拼接布局
--------
    index: 0 ─── L0 ─── L0+L1 ─── T_total
           |─ clip0 ─|─ clip1 ─|── ...  ─|

Per-clip 元数据张量（长度 num_clips）
--------------------------------------
    _motion_start_idx    [C]      – 每段首帧全局 index
    _motion_num_frames   [C]      – 每段帧数
    _motion_lengths      [C]      – 时长（秒）= (num_frames-1)/fps
    _motion_fps          [C]      – 帧率
    _motion_loop_modes   [C]      – LoopMode 整数值
    _motion_weights      [C]      – 归一化采样权重
    _motion_wrap_delta   [C, 3]   – WRAP 片段每完整循环的根体 XY 位移（Z=0）

Per-frame 张量（长度 T_total）
-------------------------------
    _frame_joint_pos      [T, D]
    _frame_joint_vel      [T, D]
    _frame_body_pos_w     [T, B, 3]
    _frame_body_quat_w    [T, B, 4]   (w, x, y, z)
    _frame_body_lin_vel_w [T, B, 3]
    _frame_body_ang_vel_w [T, B, 3]

根体 = body[:, 0, :]，不单独存储，访问时直接切片。

速度来源
--------
速度已经存储在 .npz 文件中（由 Motion.from_pos_only 或数据处理管线预计算），
MotionLib 加载时直接使用，无需再做 finite-diff。

YAML manifest 格式
------------------
    motions:
      - file: clips/walk.npz
        weight: 1.0
      - file: clips/run.npz
        weight: 2.0
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch
import yaml

from motions.motion import Motion, LoopMode
from utils.quat_math import quat_mul, quat_conjugate, slerp


# ---------------------------------------------------------------------------
# 返回类型
# ---------------------------------------------------------------------------

class MotionFrame(NamedTuple):
    """批量 (motion_id, time) 查询的全量运动学数据。

    所有张量均在同一 device 上，批次维度 N 在第 0 轴。
    """

    # 根体（body index 0 = pelvis）
    root_pos:     torch.Tensor   # [N, 3]
    root_rot:     torch.Tensor   # [N, 4]   (w, x, y, z)
    root_vel:     torch.Tensor   # [N, 3]
    root_ang_vel: torch.Tensor   # [N, 3]

    # 关节
    joint_pos: torch.Tensor      # [N, D]
    joint_vel: torch.Tensor      # [N, D]

    # 全身刚体（DeepMimic 只用 body[:,0]，BeyondMimic 用全部）
    body_pos_w:     torch.Tensor  # [N, B, 3]
    body_quat_w:    torch.Tensor  # [N, B, 4]
    body_lin_vel_w: torch.Tensor  # [N, B, 3]
    body_ang_vel_w: torch.Tensor  # [N, B, 3]


# ---------------------------------------------------------------------------
# MotionLib
# ---------------------------------------------------------------------------

class MotionLib:
    """GPU 常驻多片段运动库。

    Parameters
    ----------
    motion_file:
        单个 ``.npz`` 文件，或包含多个片段及其权重的 ``.yaml`` manifest。
    device:
        PyTorch device，例如 ``"cuda"`` 或 ``"cpu"``。
    """

    def __init__(self, motion_file: str | Path, device: str = "cuda") -> None:
        self._device = device
        self._body_names: list[str] = []
        self._load_motions(Path(motion_file))

    # ------------------------------------------------------------------
    # 公共属性
    # ------------------------------------------------------------------

    @property
    def num_motions(self) -> int:
        return int(self._motion_num_frames.shape[0])

    @property
    def dof_size(self) -> int:
        return int(self._frame_joint_pos.shape[-1])

    @property
    def num_bodies(self) -> int:
        return int(self._frame_body_pos_w.shape[1])

    @property
    def body_names(self) -> list[str]:
        """刚体名称列表（index 0 = root）。"""
        return self._body_names

    def get_total_length(self) -> float:
        """所有片段时长之和（秒）。"""
        return float(self._motion_lengths.sum())

    def get_motion_length(self, motion_ids: torch.Tensor) -> torch.Tensor:
        """查询片段时长，返回 [N]。"""
        return self._motion_lengths[motion_ids]

    def get_motion_loop_mode(self, motion_ids: torch.Tensor) -> torch.Tensor:
        """查询片段 LoopMode 整数值，返回 [N]。"""
        return self._motion_loop_modes[motion_ids]

    def body_index(self, name: str) -> int:
        """按名称查找刚体 index。"""
        try:
            return self._body_names.index(name)
        except ValueError:
            raise ValueError(f"Body '{name}' not found. Available: {self._body_names}")

    # ------------------------------------------------------------------
    # 采样接口
    # ------------------------------------------------------------------

    def sample_motions(self, n: int) -> torch.Tensor:
        """按权重分布采样 n 个片段 id，返回 [n] long。"""
        return torch.multinomial(
            self._motion_weights, num_samples=n, replacement=True
        )

    def sample_time(
        self,
        motion_ids: torch.Tensor,
        truncate_time: float | None = None,
    ) -> torch.Tensor:
        """在 [0, clip_length) 内均匀采样时间，返回 [N] float32。

        Parameters
        ----------
        motion_ids:
            [N] clip 索引
        truncate_time:
            从可用时长中减去此值（用于多步 look-ahead 时保证索引合法）。
        """
        phase = torch.rand(motion_ids.shape, device=self._device)
        motion_len = self._motion_lengths[motion_ids]
        if truncate_time is not None:
            assert truncate_time >= 0.0
            motion_len = (motion_len - truncate_time).clamp(min=0.0)
        return phase * motion_len

    # ------------------------------------------------------------------
    # 核心查询
    # ------------------------------------------------------------------

    def calc_motion_frame(
        self,
        motion_ids: torch.Tensor,
        motion_times: torch.Tensor,
    ) -> MotionFrame:
        """批量查询 (clip, time) 对应的完整运动学状态。

        完全向量化，无 Python 循环。

        Parameters
        ----------
        motion_ids   : [N] long
        motion_times : [N] float32  时间（秒），超出范围时 WRAP/CLAMP 自动处理

        Returns
        -------
        MotionFrame  所有张量形如 [N, ...]，在 self._device 上
        """
        f0, f1, blend = self._calc_frame_blend(motion_ids, motion_times)
        b1   = blend.unsqueeze(-1)          # [N, 1]      用于 [..., D] 插值
        b1b  = blend.unsqueeze(-1).unsqueeze(-1)  # [N, 1, 1] 用于 [..., B, ?] 插值

        # ---- 关节 ----
        joint_pos = (1 - b1) * self._frame_joint_pos[f0] + b1 * self._frame_joint_pos[f1]
        joint_vel = self._frame_joint_vel[f0]   # 速度不做插值（低频信号）

        # ---- 全身刚体 ----
        body_pos0 = self._frame_body_pos_w[f0]    # [N, B, 3]
        body_pos1 = self._frame_body_pos_w[f1]
        body_quat0 = self._frame_body_quat_w[f0]  # [N, B, 4]
        body_quat1 = self._frame_body_quat_w[f1]

        body_pos_w  = (1 - b1b) * body_pos0 + b1b * body_pos1  # [N, B, 3]
        body_quat_w = slerp(body_quat0, body_quat1, blend.unsqueeze(-1).expand(-1, self.num_bodies))
        body_lin_vel_w = self._frame_body_lin_vel_w[f0]   # [N, B, 3]
        body_ang_vel_w = self._frame_body_ang_vel_w[f0]   # [N, B, 3]

        # ---- WRAP 偏移（作用于根体 XY）----
        wrap_offset = self._calc_loop_offset(motion_ids, motion_times)  # [N, 3]
        body_pos_w[:, 0, :] = body_pos_w[:, 0, :] + wrap_offset

        # ---- 从 body[:, 0] 提取根体字段（保持向后兼容，disc_obs 等依赖此字段）----
        root_pos     = body_pos_w[:, 0, :]     # [N, 3]
        root_rot     = body_quat_w[:, 0, :]    # [N, 4]
        root_vel     = body_lin_vel_w[:, 0, :] # [N, 3]
        root_ang_vel = body_ang_vel_w[:, 0, :] # [N, 3]

        return MotionFrame(
            root_pos=root_pos,
            root_rot=root_rot,
            root_vel=root_vel,
            root_ang_vel=root_ang_vel,
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            body_pos_w=body_pos_w,
            body_quat_w=body_quat_w,
            body_lin_vel_w=body_lin_vel_w,
            body_ang_vel_w=body_ang_vel_w,
        )

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    def _calc_frame_blend(
        self,
        motion_ids: torch.Tensor,
        times: torch.Tensor,
    ):
        """计算 (frame_idx0, frame_idx1, blend)。"""
        num_frames  = self._motion_num_frames[motion_ids]
        start_idx   = self._motion_start_idx[motion_ids]
        motion_len  = self._motion_lengths[motion_ids]
        loop_modes  = self._motion_loop_modes[motion_ids]

        phase = times / motion_len
        wrap_mask = (loop_modes == LoopMode.WRAP.value)
        phase_wrapped = phase - torch.floor(phase)
        phase = torch.where(wrap_mask, phase_wrapped, phase.clamp(0.0, 1.0))

        frac     = phase * (num_frames - 1).float()
        local_f0 = frac.long()
        local_f1 = torch.min(local_f0 + 1, num_frames - 1)
        blend    = frac - local_f0.float()

        return start_idx + local_f0, start_idx + local_f1, blend

    def _calc_loop_offset(
        self,
        motion_ids: torch.Tensor,
        times: torch.Tensor,
    ) -> torch.Tensor:
        """WRAP 片段循环偏移量，[N, 3]。"""
        motion_len  = self._motion_lengths[motion_ids]
        wrap_deltas = self._motion_wrap_delta[motion_ids]
        num_cycles  = torch.floor(times / motion_len)
        return num_cycles.unsqueeze(-1) * wrap_deltas

    # ------------------------------------------------------------------
    # 加载管线
    # ------------------------------------------------------------------

    def _load_motions(self, motion_file: Path) -> None:
        motion_files, motion_weights = self._parse_manifest(motion_file)

        fps_list:       list[float] = []
        num_frames_list:list[int]   = []
        loop_mode_list: list[int]   = []

        joint_pos_list:      list[torch.Tensor] = []
        joint_vel_list:      list[torch.Tensor] = []
        body_pos_list:       list[torch.Tensor] = []
        body_quat_list:      list[torch.Tensor] = []
        body_lin_vel_list:   list[torch.Tensor] = []
        body_ang_vel_list:   list[torch.Tensor] = []

        base_dir = motion_file.parent
        expected_bodies: int | None = None
        expected_body_names: list[str] | None = None

        for i, (rel_path, weight) in enumerate(
            zip(motion_files, motion_weights), start=1
        ):
            path = (
                base_dir / rel_path
                if not Path(rel_path).is_absolute()
                else Path(rel_path)
            )
            print(f"[MotionLib] Loading {i}/{len(motion_files)}: {path}")
            clip = Motion.load(path)

            # 验证所有片段的刚体布局一致
            if expected_bodies is None:
                expected_bodies     = clip.num_bodies
                expected_body_names = clip.body_names
                self._body_names    = clip.body_names
            else:
                assert clip.num_bodies == expected_bodies, (
                    f"Clip {path} has {clip.num_bodies} bodies, "
                    f"expected {expected_bodies}"
                )
                assert clip.body_names == expected_body_names, (
                    f"Clip {path} body_names mismatch"
                )

            def _t(arr):
                return torch.tensor(arr, dtype=torch.float32, device=self._device)

            fps_list.append(clip.fps)
            num_frames_list.append(clip.num_frames)
            loop_mode_list.append(clip.loop_mode.value)
            joint_pos_list.append(_t(clip.joint_pos))
            joint_vel_list.append(_t(clip.joint_vel))
            body_pos_list.append(_t(clip.body_pos_w))
            body_quat_list.append(_t(clip.body_quat_w))
            body_lin_vel_list.append(_t(clip.body_lin_vel_w))
            body_ang_vel_list.append(_t(clip.body_ang_vel_w))

        # ------------------------------------------------------------------
        # Per-clip 元数据张量
        # ------------------------------------------------------------------
        self._motion_weights = torch.tensor(
            motion_weights, dtype=torch.float32, device=self._device
        )
        self._motion_weights /= self._motion_weights.sum()

        self._motion_fps = torch.tensor(
            fps_list, dtype=torch.float32, device=self._device
        )
        self._motion_num_frames = torch.tensor(
            num_frames_list, dtype=torch.long, device=self._device
        )
        self._motion_loop_modes = torch.tensor(
            loop_mode_list, dtype=torch.int, device=self._device
        )
        self._motion_lengths = (
            (self._motion_num_frames - 1).float() / self._motion_fps
        )

        # Start index：排他前缀和
        shifted = self._motion_num_frames.roll(1)
        shifted[0] = 0
        self._motion_start_idx = shifted.cumsum(0)

        # ------------------------------------------------------------------
        # Per-frame 张量（拼接）
        # ------------------------------------------------------------------
        self._frame_joint_pos      = torch.cat(joint_pos_list,     dim=0)
        self._frame_joint_vel      = torch.cat(joint_vel_list,     dim=0)
        self._frame_body_pos_w     = torch.cat(body_pos_list,      dim=0)
        self._frame_body_quat_w    = torch.cat(body_quat_list,     dim=0)
        self._frame_body_lin_vel_w = torch.cat(body_lin_vel_list,  dim=0)
        self._frame_body_ang_vel_w = torch.cat(body_ang_vel_list,  dim=0)

        # ------------------------------------------------------------------
        # WRAP delta
        # ------------------------------------------------------------------
        motion_end_idx = self._motion_num_frames.cumsum(0) - 1
        self._precompute_wrap_deltas(motion_end_idx)

        print(
            f"[MotionLib] Loaded {self.num_motions} clip(s), "
            f"total={self.get_total_length():.2f}s, "
            f"dof={self.dof_size}, bodies={self.num_bodies}"
        )

    def _precompute_wrap_deltas(self, motion_end_idx: torch.Tensor) -> None:
        """计算每个 WRAP 片段完整循环的根体 XY 位移。"""
        start_idx = self._motion_start_idx
        end_idx   = motion_end_idx

        root_pos_beg = self._frame_body_pos_w[start_idx, 0, :]  # [C, 3]
        root_pos_end = self._frame_body_pos_w[end_idx,   0, :]

        delta = root_pos_end - root_pos_beg
        delta[:, 2] = 0.0   # Z 不累加

        is_clamp = (self._motion_loop_modes != LoopMode.WRAP.value)
        delta[is_clamp] = 0.0

        self._motion_wrap_delta = delta   # [C, 3]

    @staticmethod
    def _parse_manifest(motion_file: Path) -> tuple[list[str], list[float]]:
        """解析 .yaml manifest 或单个 .npz 文件，返回 (file_paths, weights)。"""
        if motion_file.suffix in {".yaml", ".yml"}:
            with motion_file.open() as f:
                cfg = yaml.safe_load(f)
            entries = cfg["motions"]
            files   = [e["file"]         for e in entries]
            weights = [float(e["weight"]) for e in entries]
            assert all(w >= 0 for w in weights), "clip weights must be non-negative"
        else:
            files   = [str(motion_file)]
            weights = [1.0]
        return files, weights
