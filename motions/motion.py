"""Single motion clip data structure.

磁盘格式（BeyondMimic .npz）
-----------------------------
一个 .npz 文件包含以下 key：

    fps              scalar   float32   捕捉帧率
    loop_mode        scalar   int32     0=CLAMP（单次） / 1=WRAP（循环）
    joint_pos        [T, D]   float32   关节角 (rad)，G1 depth-first 顺序
    joint_vel        [T, D]   float32   关节速度 (rad/s)
    body_pos_w       [T, B, 3] float32  刚体质心位置，世界坐标系 (m)
    body_quat_w      [T, B, 4] float32  刚体朝向四元数 (w, x, y, z)，世界坐标系
    body_lin_vel_w   [T, B, 3] float32  刚体线速度，世界坐标系 (m/s)
    body_ang_vel_w   [T, B, 3] float32  刚体角速度，世界坐标系 (rad/s)
    body_names       [B]       str      刚体名称列表；index 0 = root（pelvis）

约定
----
- body_names[0] 始终是根体（pelvis），所有算法都通过 body_pos_w[:, 0] 获取根体位置。
- 旋转统一使用四元数 (w, x, y, z)，磁盘上即是最终格式，不再存 exp-map。
- joint_vel 可由 from_pos_only() 工厂函数从 joint_pos 有限差分自动推导。

适用算法
--------
DeepMimic  : joint_pos/vel + body_pos_w[:, 0] (root) + body_pos_w[:, ee] (end-effector)
BeyondMimic: joint_pos/vel + body_pos_w + body_quat_w + body_lin/ang_vel_w（全量）
AMP / ASE  : 同 BeyondMimic（disc_obs 从 MotionFrame 构建）
"""

from __future__ import annotations

import enum
from pathlib import Path
from typing import List

import numpy as np


# ---------------------------------------------------------------------------
# LoopMode
# ---------------------------------------------------------------------------

class LoopMode(enum.Enum):
    """片段超出末尾时的处理方式。"""

    CLAMP = 0  # 截断到 [0, length]   一次性动作（跳跃、翻滚等）
    WRAP  = 1  # 对 length 取模循环   周期性动作（行走、跑步等）


# ---------------------------------------------------------------------------
# Motion
# ---------------------------------------------------------------------------

class Motion:
    """一个 MoCap 片段，使用 BeyondMimic 结构化格式存储。

    Attributes
    ----------
    loop_mode       : LoopMode
    fps             : float
    joint_pos       : np.ndarray  [T, D]    float32
    joint_vel       : np.ndarray  [T, D]    float32
    body_pos_w      : np.ndarray  [T, B, 3] float32
    body_quat_w     : np.ndarray  [T, B, 4] float32  (w, x, y, z)
    body_lin_vel_w  : np.ndarray  [T, B, 3] float32
    body_ang_vel_w  : np.ndarray  [T, B, 3] float32
    body_names      : list[str]   长度 B，index 0 = root（pelvis）
    """

    def __init__(
        self,
        loop_mode: LoopMode,
        fps: float,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        body_pos_w: np.ndarray,
        body_quat_w: np.ndarray,
        body_lin_vel_w: np.ndarray,
        body_ang_vel_w: np.ndarray,
        body_names: List[str],
    ) -> None:
        T = joint_pos.shape[0]
        B = body_pos_w.shape[1]
        D = joint_pos.shape[1]

        assert joint_vel.shape     == (T, D),    f"joint_vel: {joint_vel.shape}"
        assert body_pos_w.shape    == (T, B, 3), f"body_pos_w: {body_pos_w.shape}"
        assert body_quat_w.shape   == (T, B, 4), f"body_quat_w: {body_quat_w.shape}"
        assert body_lin_vel_w.shape == (T, B, 3), f"body_lin_vel_w: {body_lin_vel_w.shape}"
        assert body_ang_vel_w.shape == (T, B, 3), f"body_ang_vel_w: {body_ang_vel_w.shape}"
        assert len(body_names) == B, f"body_names len {len(body_names)} != B={B}"
        assert T >= 2, "clip must have at least 2 frames"

        self.loop_mode      = loop_mode
        self.fps            = float(fps)
        self.joint_pos      = np.asarray(joint_pos,      dtype=np.float32)
        self.joint_vel      = np.asarray(joint_vel,      dtype=np.float32)
        self.body_pos_w     = np.asarray(body_pos_w,     dtype=np.float32)
        self.body_quat_w    = np.asarray(body_quat_w,    dtype=np.float32)
        self.body_lin_vel_w = np.asarray(body_lin_vel_w, dtype=np.float32)
        self.body_ang_vel_w = np.asarray(body_ang_vel_w, dtype=np.float32)
        self.body_names     = list(body_names)

    # ------------------------------------------------------------------
    # 基本属性
    # ------------------------------------------------------------------

    @property
    def num_frames(self) -> int:
        return self.joint_pos.shape[0]

    @property
    def num_bodies(self) -> int:
        return self.body_pos_w.shape[1]

    @property
    def dof_size(self) -> int:
        return self.joint_pos.shape[1]

    @property
    def duration(self) -> float:
        """片段时长（秒）。最后一帧是端点，帧间距 = 1/fps。"""
        return float(self.num_frames - 1) / self.fps

    def body_index(self, name: str) -> int:
        """按名称查找刚体 index，找不到则抛出 ValueError。"""
        try:
            return self.body_names.index(name)
        except ValueError:
            raise ValueError(f"Body '{name}' not found. Available: {self.body_names}")

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """序列化为压缩 .npz 文件。"""
        path = Path(path)
        np.savez_compressed(
            path,
            fps          = np.float32(self.fps),
            loop_mode    = np.int32(self.loop_mode.value),
            joint_pos    = self.joint_pos,
            joint_vel    = self.joint_vel,
            body_pos_w   = self.body_pos_w,
            body_quat_w  = self.body_quat_w,
            body_lin_vel_w = self.body_lin_vel_w,
            body_ang_vel_w = self.body_ang_vel_w,
            body_names   = np.array(self.body_names),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Motion":
        """从 .npz 文件反序列化。"""
        path = Path(path)
        # 允许没有 .npz 后缀的路径（np.load 会自动加）
        d = np.load(path, allow_pickle=False)
        return cls(
            loop_mode      = LoopMode(int(d["loop_mode"])),
            fps            = float(d["fps"]),
            joint_pos      = d["joint_pos"],
            joint_vel      = d["joint_vel"],
            body_pos_w     = d["body_pos_w"],
            body_quat_w    = d["body_quat_w"],
            body_lin_vel_w = d["body_lin_vel_w"],
            body_ang_vel_w = d["body_ang_vel_w"],
            body_names     = list(d["body_names"]),
        )

    # ------------------------------------------------------------------
    # 工厂方法：仅有位置数据时自动补算速度
    # ------------------------------------------------------------------

    @classmethod
    def from_pos_only(
        cls,
        loop_mode: LoopMode,
        fps: float,
        joint_pos: np.ndarray,      # [T, D]
        body_pos_w: np.ndarray,     # [T, B, 3]
        body_quat_w: np.ndarray,    # [T, B, 4]  (w, x, y, z)
        body_names: List[str],
    ) -> "Motion":
        """从仅有位置/朝向数据的源（如 MimicKit .pkl）创建 Motion。

        速度通过有限差分推导：
            joint_vel[t]      = fps * (joint_pos[t+1]  - joint_pos[t])
            body_lin_vel_w[t] = fps * (body_pos_w[t+1] - body_pos_w[t])
            body_ang_vel_w[t] = fps * quat_to_angular_vel(body_quat_w[t], body_quat_w[t+1])

        最后一帧的速度从倒数第二帧复制。
        """
        fps_f = float(fps)
        T = joint_pos.shape[0]

        # ---- joint velocity ----
        jv = np.zeros_like(joint_pos)
        jv[:-1] = fps_f * (joint_pos[1:] - joint_pos[:-1])
        jv[-1]  = jv[-2]

        # ---- body linear velocity ----
        blv = np.zeros_like(body_pos_w)
        blv[:-1] = fps_f * (body_pos_w[1:] - body_pos_w[:-1])
        blv[-1]  = blv[-2]

        # ---- body angular velocity（近似：旋转差的向量部分 * 2 * fps）----
        # 对于小角速度，q_{t+1} ≈ q_t + (dt/2) * [0, ω] * q_t
        # 反解：ω ≈ 2*fps * (q_t^{-1} * q_{t+1}).xyz
        # 这与 exp-map 近似等价，适合 60fps 以上的 MoCap 数据
        bav = np.zeros_like(body_pos_w)  # [T, B, 3]
        q0 = body_quat_w[:-1]  # [T-1, B, 4]  (w, x, y, z)
        q1 = body_quat_w[1:]
        # q0 的共轭（逆）：(w, -x, -y, -z)
        q0_conj = q0 * np.array([1.0, -1.0, -1.0, -1.0], dtype=np.float32)
        # 四元数乘法 q0_conj * q1
        dq = _quat_mul_np(q0_conj, q1)                       # [T-1, B, 4]
        # 角速度 ≈ 2 * fps * dq.xyz（符号取正半球）
        # 保证 w >= 0（取短路弧）
        w_sign = np.sign(dq[..., 0:1])
        w_sign[w_sign == 0] = 1.0
        dq = dq * w_sign
        bav[:-1] = 2.0 * fps_f * dq[..., 1:]                 # [T-1, B, 3]
        bav[-1]  = bav[-2]

        return cls(
            loop_mode      = loop_mode,
            fps            = fps_f,
            joint_pos      = np.asarray(joint_pos, dtype=np.float32),
            joint_vel      = jv.astype(np.float32),
            body_pos_w     = np.asarray(body_pos_w, dtype=np.float32),
            body_quat_w    = np.asarray(body_quat_w, dtype=np.float32),
            body_lin_vel_w = blv.astype(np.float32),
            body_ang_vel_w = bav.astype(np.float32),
            body_names     = list(body_names),
        )

    def __repr__(self) -> str:
        return (
            f"Motion(loop={self.loop_mode.name}, fps={self.fps}, "
            f"T={self.num_frames}, B={self.num_bodies}, D={self.dof_size}, "
            f"duration={self.duration:.2f}s)"
        )


# ---------------------------------------------------------------------------
# 内部辅助：numpy 四元数乘法（无 torch 依赖）
# ---------------------------------------------------------------------------

def _quat_mul_np(q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    """Hamilton product q0 * q1，约定 (w, x, y, z)。

    Args:
        q0, q1: [..., 4]
    Returns:
        [..., 4]
    """
    w0, x0, y0, z0 = q0[..., 0], q0[..., 1], q0[..., 2], q0[..., 3]
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    return np.stack([
        w0*w1 - x0*x1 - y0*y1 - z0*z1,
        w0*x1 + x0*w1 + y0*z1 - z0*y1,
        w0*y1 - x0*z1 + y0*w1 + z0*x1,
        w0*z1 + x0*y1 - y0*x1 + z0*w1,
    ], axis=-1).astype(np.float32)
