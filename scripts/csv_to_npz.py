"""Convert a G1 CSV motion file to a local HumanoidMimic BeyondMimic `.npz` clip.

目标
----
参考 `whole_body_tracking/scripts/csv_to_npz.py` 的输入列布局：

    root_pos(3), root_quat_xyzw(4), joint_pos(29)

将单条 CSV 轨迹离线转换为 HumanoidMimic `Motion` 所要求的 BeyondMimic
结构化 `.npz`：

    fps
    loop_mode
    joint_pos
    joint_vel
    body_pos_w
    body_quat_w
    body_lin_vel_w
    body_ang_vel_w
    body_names

与 whole_body_tracking 脚本的差异
----------------------------------
- **不依赖 Isaac Sim / Isaac Lab**
- **不上传 wandb**
- **只输出本地 `.npz`**
- 使用 **本地 MuJoCo 正运动学** 离线重建 body-level 状态：
    - 读入 CSV 的 root pose + 29 维关节角
    - 将姿态写入 G1 MuJoCo model 的 `qpos`
    - 调用 `mj_forward`
    - 读取所有 rigid bodies 的世界系位置/朝向
    - 再由 `Motion.from_pos_only(...)` 自动补齐线速度/角速度

注意
----
这份转换脚本产出的 `.npz` 已经是基于真实 G1 MuJoCo 模型做正运动学重建的
body-level motion，可直接作为 HumanoidMimic 四个算法共享的统一 motion 数据源。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from mjlab.asset_zoo.robots import get_g1_robot_cfg
from motions.motion import LoopMode, Motion
from robots.g1_constants import DOF_SIZE, JOINT_NAMES

# 这里采用 HumanoidMimic 当前 G1 runnable cfg 中的默认 tracked body 名称。

def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert G1 CSV motion to HumanoidMimic .npz")
    parser.add_argument("--input-file", type=Path, required=True, help="Path to source CSV file")
    parser.add_argument("--input-fps", type=float, default=30.0, help="FPS of the input CSV")
    parser.add_argument(
        "--frame-range",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="Optional inclusive 1-based frame range to slice from CSV",
    )
    parser.add_argument("--output-file", type=Path, required=True, help="Output .npz file path")
    parser.add_argument(
        "--loop-mode",
        choices=("clamp", "wrap"),
        default="clamp",
        help="Loop mode written into the output motion clip",
    )
    return parser


def _load_csv(input_file: Path, frame_range: tuple[int, int] | None) -> np.ndarray:
    if frame_range is None:
        motion = np.loadtxt(input_file, delimiter=",", dtype=np.float32)
    else:
        start, end = frame_range
        if start < 1 or end < start:
            raise ValueError(f"Invalid frame range: {frame_range}")
        motion = np.loadtxt(
            input_file,
            delimiter=",",
            skiprows=start - 1,
            max_rows=end - start + 1,
            dtype=np.float32,
        )
    if motion.ndim != 2:
        raise ValueError(f"Expected 2D CSV matrix, got shape={motion.shape}")
    expected_cols = 3 + 4 + DOF_SIZE
    if motion.shape[1] != expected_cols:
        raise ValueError(
            f"Expected {expected_cols} columns = root_pos(3)+root_quat(4)+joint_pos({DOF_SIZE}), got {motion.shape[1]}"
        )
    if motion.shape[0] < 2:
        raise ValueError("Need at least 2 frames to build a motion clip")
    return motion


def _xyzw_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
    return quat_xyzw[:, [3, 0, 1, 2]].astype(np.float32)


def _normalize_quat(quat_wxyz: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(quat_wxyz, axis=-1, keepdims=True)
    norm = np.clip(norm, 1e-8, None)
    return (quat_wxyz / norm).astype(np.float32)


def _build_g1_model() -> tuple[mujoco.MjModel, mujoco.MjData, list[str], list[int]]:
    """Create a local MuJoCo G1 model for offline forward kinematics."""
    spec = get_g1_robot_cfg().spec_fn()
    model = spec.compile()
    data = mujoco.MjData(model)

    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)]
    body_ids = list(range(1, model.nbody))
    return model, data, body_names, body_ids


def _reconstruct_body_state_from_fk(
    root_pos_w: np.ndarray,
    root_quat_w: np.ndarray,
    joint_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Run offline MuJoCo forward kinematics for every frame.

    Returns
    -------
    body_pos_w : [T, B, 3]
    body_quat_w: [T, B, 4] (w, x, y, z)
    body_names : list[str]
    """
    model, data, body_names, body_ids = _build_g1_model()

    num_frames = joint_pos.shape[0]
    num_bodies = len(body_ids)
    body_pos_w = np.zeros((num_frames, num_bodies, 3), dtype=np.float32)
    body_quat_w = np.zeros((num_frames, num_bodies, 4), dtype=np.float32)

    for t in range(num_frames):
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0
        data.qpos[0:3] = root_pos_w[t]
        data.qpos[3:7] = root_quat_w[t]
        data.qpos[7 : 7 + DOF_SIZE] = joint_pos[t]
        mujoco.mj_forward(model, data)

        body_pos_w[t] = data.xpos[body_ids]
        body_quat_w[t] = data.xquat[body_ids]

    return body_pos_w.astype(np.float32), body_quat_w.astype(np.float32), body_names


def convert_csv_to_motion(
    csv_data: np.ndarray,
    fps: float,
    loop_mode: LoopMode,
) -> Motion:
    root_pos_w = csv_data[:, :3].astype(np.float32)
    root_quat_w = _normalize_quat(_xyzw_to_wxyz(csv_data[:, 3:7]))
    joint_pos = csv_data[:, 7 : 7 + DOF_SIZE].astype(np.float32)

    body_pos_w, body_quat_w, body_names = _reconstruct_body_state_from_fk(
        root_pos_w=root_pos_w,
        root_quat_w=root_quat_w,
        joint_pos=joint_pos,
    )

    motion = Motion.from_pos_only(
        loop_mode=loop_mode,
        fps=fps,
        joint_pos=joint_pos,
        body_pos_w=body_pos_w,
        body_quat_w=body_quat_w,
        body_names=body_names,
    )
    return motion


def main() -> None:
    parser = _build_argparser()
    args = parser.parse_args()

    csv_data = _load_csv(args.input_file, tuple(args.frame_range) if args.frame_range else None)
    loop_mode = LoopMode.WRAP if args.loop_mode == "wrap" else LoopMode.CLAMP
    motion = convert_csv_to_motion(csv_data, fps=args.input_fps, loop_mode=loop_mode)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    motion.save(args.output_file)

    print(f"Saved motion to: {args.output_file}")
    print(motion)
    print(f"joint names ({DOF_SIZE}): {JOINT_NAMES}")
    print(f"body names ({len(motion.body_names)}): {motion.body_names}")


if __name__ == "__main__":
    main()
