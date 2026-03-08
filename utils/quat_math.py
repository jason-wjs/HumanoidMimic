"""四元数与刚体旋转工具（PyTorch，运行时使用）。

约定
----
- 四元数格式：(w, x, y, z)，实部在前
- 所有函数支持任意批次前缀维度 [... , 4] / [..., 3]
- 无外部依赖，只用 torch

使用方
------
    from utils.quat_math import quat_mul, quat_conjugate, quat_rotate_vec, slerp

被以下模块导入
--------------
- motions/motion_lib.py   （slerp、quat_mul、quat_conjugate）
- envs/mdp/commands.py    （quat_mul、quat_conjugate、quat_rotate_vec）
- envs/mdp/rewards.py     （未来：quat_to_heading、wrap_to_pi 等）
"""

from __future__ import annotations

import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# 基础运算
# ---------------------------------------------------------------------------

def quat_conjugate(q: Tensor) -> Tensor:
    """单位四元数的共轭（即逆）：(w, x, y, z) → (w, -x, -y, -z)。

    Args:
        q: [..., 4]
    Returns:
        [..., 4]
    """
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0])


def quat_mul(q0: Tensor, q1: Tensor) -> Tensor:
    """Hamilton 乘积 q0 * q1，约定 (w, x, y, z)。

    Args:
        q0: [..., 4]
        q1: [..., 4]
    Returns:
        [..., 4]
    """
    w0, x0, y0, z0 = q0.unbind(-1)
    w1, x1, y1, z1 = q1.unbind(-1)
    return torch.stack([
        w0*w1 - x0*x1 - y0*y1 - z0*z1,
        w0*x1 + x0*w1 + y0*z1 - z0*y1,
        w0*y1 - x0*z1 + y0*w1 + z0*x1,
        w0*z1 + x0*y1 - y0*x1 + z0*w1,
    ], dim=-1)


def quat_rotate_vec(q: Tensor, v: Tensor) -> Tensor:
    """用四元数 q 旋转向量 v：v' = q * (0,v) * q^{-1} 的虚部。

    Args:
        q: [..., 4]  (w, x, y, z)，应为单位四元数
        v: [..., 3]
    Returns:
        [..., 3]
    """
    zero  = torch.zeros_like(v[..., :1])
    v_q   = torch.cat([zero, v], dim=-1)          # [..., 4] 纯四元数
    result = quat_mul(quat_mul(q, v_q), quat_conjugate(q))
    return result[..., 1:]                         # 取虚部


# ---------------------------------------------------------------------------
# 插值
# ---------------------------------------------------------------------------

def slerp(q0: Tensor, q1: Tensor, t: Tensor) -> Tensor:
    """球面线性插值，支持任意前缀维度。

    Args:
        q0, q1: [..., 4]  单位四元数 (w, x, y, z)
        t:      [...]     混合系数 ∈ [0, 1]，比 q0 少一个尾部维度
    Returns:
        [..., 4]
    """
    dot = (q0 * q1).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    # 取短弧（确保 dot ≥ 0）
    q1  = torch.where(dot < 0.0, -q1, q1)
    dot = dot.abs()

    t_u    = t.unsqueeze(-1)                              # [..., 1]
    linear = (1.0 - t_u) * q0 + t_u * q1                 # 线性退化路径

    theta = torch.acos(dot.clamp(max=1.0 - 1e-7))
    sin_t = torch.sin(theta)
    result = (torch.sin((1.0 - t_u) * theta) * q0 +
              torch.sin(t_u * theta) * q1) / sin_t

    # 接近平行时（dot ≈ 1）退化为线性插值，避免除零
    return torch.where(dot > (1.0 - 1e-7), linear, result)


# ---------------------------------------------------------------------------
# 预留扩展（rewards.py / observations.py 将会用到）
# ---------------------------------------------------------------------------

def quat_to_heading(q: Tensor) -> Tensor:
    """从四元数提取绕 Z 轴的偏航角（yaw），单位弧度。

    只考虑 XY 平面投影，适合人形机器人的水平朝向误差。

    Args:
        q: [..., 4]  (w, x, y, z)
    Returns:
        [...] 弧度，范围 (-π, π]
    """
    w, x, y, z = q.unbind(-1)
    # yaw = atan2(2*(w*z + x*y), 1 - 2*(y^2 + z^2))
    yaw = torch.atan2(2.0 * (w * z + x * y),
                      1.0 - 2.0 * (y * y + z * z))
    return yaw


def wrap_to_pi(angle: Tensor) -> Tensor:
    """将角度包裹到 (-π, π]。

    Args:
        angle: [...] 弧度
    Returns:
        [...] 弧度
    """
    return (angle + torch.pi) % (2 * torch.pi) - torch.pi


__all__ = [
    "quat_conjugate",
    "quat_mul",
    "quat_rotate_vec",
    "slerp",
    "quat_to_heading",
    "wrap_to_pi",
]
