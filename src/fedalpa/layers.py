"""Grouping of model parameters into the layers that are scheduled."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

Grouping = str | Callable[[str], str]


@dataclass(frozen=True)
class Layer:
    """A schedulable unit: one or more parameter tensors that share an interval."""

    name: str
    params: tuple[str, ...]
    numel: int


def group_parameters(model: nn.Module, grouping: Grouping = "tensor") -> list[Layer]:
    """Group trainable parameters into layers.

    Args:
        model: the model whose ``named_parameters`` define the layers.
        grouping: ``"tensor"`` makes every parameter tensor its own layer,
            ``"module"`` puts all parameters of one module in one layer (e.g.
            ``conv.weight`` and ``conv.bias``), or pass a callable that maps a
            parameter name to a layer key.

    Returns:
        Layers in the order their first parameter appears in the model.
    """
    if grouping == "tensor":
        key_fn: Callable[[str], str] = lambda n: n
    elif grouping == "module":
        key_fn = lambda n: n.rsplit(".", 1)[0] if "." in n else n
    elif callable(grouping):
        key_fn = grouping
    else:
        raise ValueError(f"unknown grouping {grouping!r}")

    groups: OrderedDict[str, list[tuple[str, torch.Tensor]]] = OrderedDict()
    for name, p in model.named_parameters():
        if p.requires_grad:
            groups.setdefault(key_fn(name), []).append((name, p))
    return [
        Layer(key, tuple(n for n, _ in ps), sum(p.numel() for _, p in ps))
        for key, ps in groups.items()
    ]
