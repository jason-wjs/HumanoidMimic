"""
learning/infra/networks.py
--------------------------
MLP 工厂函数与模块。

设计原则
--------
- 纯 PyTorch，无 mjlab / motions 依赖。
- `build_mlp` 是函数式接口，返回 nn.Sequential，适合嵌入任意 nn.Module。
- `MLP` 是面向对象封装，保存超参数，repr 友好。

使用示例
--------
    from learning.infra.networks import build_mlp, MLP

    # 函数式：input_dim=128, hidden=[256,256], output=64, 隐层 ELU，输出线性
    net = build_mlp([128, 256, 256, 64], activation="elu", output_activation=None)

    # 面向对象
    mlp = MLP(input_dim=128, hidden_dims=[256, 256], output_dim=64, activation="elu")
    y = mlp(x)
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# 激活函数注册表
# ---------------------------------------------------------------------------

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "elu": nn.ELU,
    "tanh": nn.Tanh,
    "selu": nn.SELU,
    "leaky_relu": nn.LeakyReLU,
    "sigmoid": nn.Sigmoid,
    "none": nn.Identity,
}


def _get_activation(name: Optional[str]) -> nn.Module:
    """
    按名称返回激活函数实例。
    name=None 或 name="none" 均返回 nn.Identity（即线性输出）。
    """
    if name is None:
        return nn.Identity()
    key = name.lower()
    if key not in _ACTIVATIONS:
        raise ValueError(
            f"未知激活函数 '{name}'，支持: {list(_ACTIVATIONS.keys())}"
        )
    return _ACTIVATIONS[key]()


# ---------------------------------------------------------------------------
# 函数式接口
# ---------------------------------------------------------------------------


def build_mlp(
    sizes: Sequence[int],
    activation: str = "elu",
    output_activation: Optional[str] = None,
) -> nn.Sequential:
    """
    构建全连接 MLP。

    Parameters
    ----------
    sizes : Sequence[int]
        各层宽度，包含输入层和输出层。
        例如 [obs_dim, 256, 256, act_dim]。
    activation : str
        隐藏层激活函数名称（默认 ELU）。
    output_activation : str | None
        输出层激活函数名称；None 表示线性输出。

    Returns
    -------
    nn.Sequential
        可直接 forward() 的网络。

    Notes
    -----
    层结构示意（sizes=[A, B, C, D]）：
        Linear(A→B) → act  →  Linear(B→C) → act  →  Linear(C→D) → output_act
    """
    if len(sizes) < 2:
        raise ValueError(f"sizes 至少需要 2 个元素（输入+输出），实际: {sizes}")

    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        is_last = i == len(sizes) - 2
        if is_last:
            layers.append(_get_activation(output_activation))
        else:
            layers.append(_get_activation(activation))

    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# 面向对象封装
# ---------------------------------------------------------------------------


class MLP(nn.Module):
    """
    带超参数记录的 MLP。

    与 build_mlp 完全等价，但额外保存了 input_dim / hidden_dims / output_dim
    等字段，便于打印、序列化和单元测试。

    Parameters
    ----------
    input_dim : int
    hidden_dims : List[int]
        隐藏层宽度列表，可以为空（退化为单线性层）。
    output_dim : int
    activation : str
        隐藏层激活函数（默认 ELU）。
    output_activation : str | None
        输出层激活函数（默认 None，即线性输出）。
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        activation: str = "elu",
        output_activation: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.activation_name = activation
        self.output_activation_name = output_activation

        sizes = [input_dim] + hidden_dims + [output_dim]
        self.net = build_mlp(sizes, activation=activation, output_activation=output_activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"MLP(input={self.input_dim}, "
            f"hidden={self.hidden_dims}, "
            f"output={self.output_dim}, "
            f"act={self.activation_name}, "
            f"out_act={self.output_activation_name})"
        )
