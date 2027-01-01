"""Local SGD with the whole training step captured in a CUDA graph.

At batch size 32, ResNet-20 training is dominated by kernel-launch overhead, so
one captured graph (forward, backward, SGD update) is replayed per step. Client
models are swapped in by copying into the same parameter tensors in place, so the
captured graph stays valid.

The SGD update matches ``torch.optim.SGD(momentum, weight_decay)`` with dampening 0
and no Nesterov: ``buf = m * buf + (g + wd * p); p -= lr * buf``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GraphedSGDTrainer:
    """SGD with momentum for one model, reused by all clients.

    ``wd_mask`` selects the parameters that get weight decay (default: all).
    """

    def __init__(self, model: nn.Module, input_shape, batch_size: int, momentum: float,
                 weight_decay: float, amp: bool = False, use_graph: bool = True,
                 wd_mask: list[bool] | None = None):
        self.model = model
        self.dev = next(model.parameters()).device
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.wd_idx = [i for i, m in enumerate(wd_mask or [True] * len(self.params)) if m]
        self.bufs = [torch.zeros_like(p) for p in self.params]
        self.momentum, self.wd, self.amp = momentum, weight_decay, amp
        self.lr = torch.tensor(0.0, device=self.dev)
        self.sx = torch.zeros(batch_size, *input_shape, device=self.dev)
        self.sy = torch.zeros(batch_size, dtype=torch.long, device=self.dev)
        self.graph = None
        if use_graph and self.dev.type == "cuda":
            self._capture()

    def _step(self):
        with torch.autocast("cuda", torch.bfloat16, enabled=self.amp, cache_enabled=False):
            loss = F.cross_entropy(self.model(self.sx), self.sy)
        loss.backward()
        with torch.no_grad():
            grads = [p.grad for p in self.params]
            if self.wd and self.wd_idx:
                torch._foreach_add_([grads[i] for i in self.wd_idx],
                                    [self.params[i] for i in self.wd_idx], alpha=self.wd)
            torch._foreach_mul_(self.bufs, self.momentum)
            torch._foreach_add_(self.bufs, grads)
            torch._foreach_add_(self.params, torch._foreach_mul(self.bufs, self.lr), alpha=-1.0)

    def _capture(self):
        state = {k: v.clone() for k, v in self.model.state_dict().items()}
        self.model.train()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):  # warm-up outside the graph
                for p in self.params:
                    p.grad = None
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        for p in self.params:
            p.grad = None
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._step()
        self.model.load_state_dict(state)
        self.reset_momentum()

    def set_lr(self, lr: float) -> None:
        self.lr.fill_(lr)

    @torch.no_grad()
    def reset_momentum(self) -> None:
        torch._foreach_zero_(self.bufs)

    def get_momentum(self) -> list[torch.Tensor]:
        return [b.clone() for b in self.bufs]

    @torch.no_grad()
    def set_momentum(self, bufs: list[torch.Tensor]) -> None:
        torch._foreach_copy_(self.bufs, bufs)

    def step(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.sx.copy_(x)
        self.sy.copy_(y)
        self.model.train()
        if self.graph is not None:
            self.graph.replay()
        else:
            for p in self.params:
                p.grad = None
            self._step()
