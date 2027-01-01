"""Layer-wise (partial) aggregation server.

One class covers FedAvg, Partial Model Averaging, FedLAMA and FedALPA. They
differ in the per-layer intervals, in whether a layer is averaged whole or a
subset of its coordinates at a time, and in whether the intervals adapt to
layer discrepancy. :mod:`fedalpa.presets` holds the four configurations.

Time is counted in aggregation events: one event is one call of
:meth:`LayerwisePartialServer.aggregate`. The caller decides how many local
SGD steps an event spans and how many events make a client-sampling round.
Equation numbers refer to the FedALPA paper.

Typical use (FedALPA, tau' = 10, phi = 4)::

    server = fedalpa.fedalpa(model, phi=4)
    for rnd in range(rounds):
        clients = sample_clients()
        for event in range(4):
            plan = server.plan()
            for client in clients:
                client.train(local_steps=10)
                server.receive(plan.extract(client.state_dict()), weight=1.0)
            done = server.aggregate()
            for client in clients:
                done.merge(client.state_dict(), server.global_state)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
from torch import nn

from .discrepancy import DiscrepancyTracker
from .layers import Grouping, group_parameters
from .partition import CoordinatePartition
from .scheduling import assign_intervals, select_high_discrepancy, select_high_discrepancy_fedlama

StateDict = Mapping[str, torch.Tensor]


@dataclass
class CommCounter:
    """Communication accounting.

    Attributes:
        params_per_client: cumulative cost C of Eq. 12, i.e. the parameters one
            participating client uploads, summed over events.
        params_total: parameters uploaded, summed over all participating clients.
        buffers_total: non-trainable floating-point state (e.g. BatchNorm running
            statistics) uploaded, summed over clients. Not part of Eq. 12.
        events: number of aggregation events so far.
    """

    params_per_client: int = 0
    params_total: int = 0
    buffers_total: int = 0
    events: int = 0


@dataclass(frozen=True)
class SyncPlan:
    """What is synchronised in one aggregation event.

    ``indices[name]`` holds the flat coordinate indices of parameter ``name`` to
    exchange, or ``None`` for the whole tensor. Parameters not in ``indices``
    are not exchanged in this event. ``buffers`` lists buffers that are
    exchanged whole.
    """

    event: int
    indices: dict[str, torch.Tensor | None]
    buffers: tuple[str, ...]
    layers: tuple[int, ...]  # indices of layers that take part
    num_params: int  # parameters uploaded per client (Eq. 12 increment)
    num_buffer_values: int

    def extract(self, state: StateDict) -> dict[str, torch.Tensor]:
        """Pick what a client uploads from its local ``state`` (Alg. 1, line 22)."""
        out: dict[str, torch.Tensor] = {}
        for name, idx in self.indices.items():
            t = state[name].detach()
            out[name] = t.clone() if idx is None else t.reshape(-1)[idx.to(t.device)]
        for name in self.buffers:
            out[name] = state[name].detach().clone()
        return out

    @torch.no_grad()
    def merge(self, dst: StateDict, src: StateDict) -> None:
        """Copy this event's synchronised coordinates from ``src`` into ``dst`` in place.

        Use it to bring client models in step with the server after an event
        without overwriting their unsynchronised coordinates::

            plan.merge(client_model.state_dict(), server.global_state)
        """
        for name, idx in self.indices.items():
            d, s = dst[name], src[name].to(dst[name].device)
            if idx is None:
                d.copy_(s)
            else:
                idx = idx.to(d.device)
                if d.is_contiguous():
                    d.view(-1)[idx] = s.reshape(-1)[idx]
                else:  # e.g. channels_last: indices refer to the logical (row-major) order
                    tmp = d.contiguous()
                    tmp.view(-1)[idx] = s.reshape(-1)[idx]
                    d.copy_(tmp)
        for name in self.buffers:
            dst[name].copy_(src[name].to(dst[name].device))


class LayerwisePartialServer:
    """Server-side state and aggregation for layer-wise (partial) synchronisation.

    Args:
        model: defines the parameter shapes, the layer grouping and the initial
            global model. It is not modified.
        fast_interval: interval, in events, of high-discrepancy layers.
        slow_interval: interval, in events, of the other layers.
        partial: if True, a layer with interval k sends 1/k of its coordinates
            in every event, cycling through k disjoint subsets (Eqs. 7-10). If
            False, the whole layer is sent once every k events.
        adaptive: if True, intervals are re-assigned from layer discrepancies
            every ``schedule_every`` events. If False, every layer keeps
            ``fast_interval``.
        schedule_every: events between interval re-assignments. Defaults to
            ``slow_interval``.
        grouping: how parameters form layers; see :func:`fedalpa.layers.group_parameters`.
        partition: ``"random"`` or ``"contiguous"`` coordinate subsets.
        sync_buffers: average floating-point buffers (e.g. BatchNorm running
            statistics) in every event. Integer buffers are left unchanged.
        seed: seed for the coordinate partitions.
        discrepancy_per_interval: divide each layer's squared deviation by its
            current interval, so that a layer averaged every k events is not
            ranked higher only because it drifted for k events.
        discrepancy_ref: what client deviations are measured against.
            ``"start"``: the global model before this event's aggregation
            (FedALPA). ``"mean"``: the mean of the clients' uploads (FedLAMA).
        selection: ``"fedalpa"`` (:func:`~fedalpa.scheduling.select_high_discrepancy`)
            or ``"fedlama"`` (:func:`~fedalpa.scheduling.select_high_discrepancy_fedlama`).
        slowable: optional predicate on parameter names. A layer can get the
            slow interval only if all its parameters pass it.
        schedule_after: leave every layer at ``fast_interval`` until more than
            this many events have passed.
        device: where the global model lives. Defaults to the model's device.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        fast_interval: int = 10,
        slow_interval: int = 40,
        partial: bool = True,
        adaptive: bool = True,
        schedule_every: int | None = None,
        grouping: Grouping = "tensor",
        partition: str = "random",
        sync_buffers: bool = True,
        seed: int = 0,
        discrepancy_per_interval: bool = False,
        discrepancy_ref: str = "start",
        selection: str = "fedalpa",
        slowable: Callable[[str], bool] | None = None,
        schedule_after: int = 0,
        device: torch.device | str | None = None,
    ) -> None:
        if fast_interval < 1 or slow_interval < fast_interval:
            raise ValueError("need 1 <= fast_interval <= slow_interval")
        self.fast, self.slow = fast_interval, slow_interval
        self.partial, self.adaptive = partial, adaptive
        self.schedule_every = schedule_every or slow_interval
        self.partition_mode = partition
        self.discrepancy_per_interval = discrepancy_per_interval
        if discrepancy_ref not in ("start", "mean"):
            raise ValueError("discrepancy_ref must be 'start' or 'mean'")
        self.discrepancy_ref = discrepancy_ref
        if selection not in ("fedalpa", "fedlama"):
            raise ValueError("selection must be 'fedalpa' or 'fedlama'")
        self.selection, self.schedule_after = selection, schedule_after
        self._gen = torch.Generator().manual_seed(seed)

        # Stored contiguous, so flat coordinate indices follow the logical (row-major)
        # order whatever the model's memory format.
        self.global_state: dict[str, torch.Tensor] = {
            k: v.detach().to(device).clone(memory_format=torch.contiguous_format)
            for k, v in model.state_dict().items()
        }
        self.layers = group_parameters(model, grouping)
        param_names = {p for layer in self.layers for p in layer.params}
        self.slowable = [slowable is None or all(slowable(n) for n in layer.params) for layer in self.layers]
        self._build_flat()
        self.buffer_names: tuple[str, ...] = tuple(
            n
            for n, t in self.global_state.items()
            if n not in param_names and sync_buffers and t.is_floating_point()
        )

        # Every layer starts at the fast interval (Alg. 1, line 4).
        self.intervals: list[int] = [self.fast] * len(self.layers)
        self._partitions: dict[str, CoordinatePartition] = {}
        self._repartition(range(len(self.layers)))

        self.event = 0
        self.comm = CommCounter()
        self.discrepancy = DiscrepancyTracker(len(self.layers))
        self.schedule_history: list[tuple[int, list[int]]] = [(0, list(self.intervals))]
        self._plan: SyncPlan | None = None
        self._flat_cache: dict = {}
        self._reset_accumulators()

    def _build_flat(self) -> None:
        """Put all trainable parameters of the global model in one flat buffer.

        ``global_state`` entries for parameters become views of ``self.flat``, so
        the dict and the flat API always agree. Skipped (``flat = None``) if the
        parameters do not share one dtype and device.
        """
        self.param_names: tuple[str, ...] = tuple(p for layer in self.layers for p in layer.params)
        self.param_numels: tuple[int, ...] = tuple(self.global_state[n].numel() for n in self.param_names)
        self.param_offsets: dict[str, int] = {}
        off = 0
        for n, k in zip(self.param_names, self.param_numels):
            self.param_offsets[n] = off
            off += k
        self.flat: torch.Tensor | None = None
        kinds = {(self.global_state[n].dtype, self.global_state[n].device) for n in self.param_names}
        if len(kinds) != 1:
            return
        dtype, dev = kinds.pop()
        self.flat = torch.empty(off, dtype=dtype, device=dev)
        for n, k in zip(self.param_names, self.param_numels):
            o, t = self.param_offsets[n], self.global_state[n]
            self.flat[o : o + k].copy_(t.reshape(-1))
            self.global_state[n] = self.flat[o : o + k].view(t.shape)

    def flat_index(self, plan: SyncPlan | None = None) -> torch.Tensor:
        """Positions in :attr:`flat` of the coordinates exchanged in ``plan``
        (default: the current event), in a fixed order. Use with
        :meth:`receive_flat` and to merge into flat client models::

            idx = server.flat_index()
            server.receive_flat(client_flat[idx], weight)
            ...
            done = server.aggregate()
            client_flat[server.flat_index(done)] = server.flat[server.flat_index(done)]
        """
        if self.flat is None:
            raise RuntimeError("flat API unavailable: parameters differ in dtype or device")
        plan = plan or self.plan()
        cached = self._flat_cache.get(id(plan))
        if cached is not None and cached[0] is plan:
            return cached[1]
        parts, seg = [], []
        dev = self.flat.device
        for li in plan.layers:
            for n in self.layers[li].params:
                o, idx = self.param_offsets[n], plan.indices[n]
                if idx is None:
                    parts.append(torch.arange(o, o + self.global_state[n].numel(), device=dev))
                else:
                    parts.append(idx.to(dev) + o)
                seg.append(torch.full((parts[-1].numel(),), li, device=dev, dtype=torch.long))
        idx = torch.cat(parts) if parts else torch.empty(0, dtype=torch.long, device=dev)
        segs = torch.cat(seg) if seg else torch.empty(0, dtype=torch.long, device=dev)
        self._flat_cache = {id(plan): (plan, idx, segs)}
        return idx

    # ------------------------------------------------------------------ planning
    def plan(self) -> SyncPlan:
        """The synchronisation plan for the current event."""
        if self._plan is None:
            self._plan = self._make_plan(self.event)
        return self._plan

    def _make_plan(self, event: int) -> SyncPlan:
        indices: dict[str, torch.Tensor | None] = {}
        layers: list[int] = []
        num = 0
        for li, layer in enumerate(self.layers):
            k = self.intervals[li]
            if self.partial:
                for name in layer.params:
                    if k == 1:
                        indices[name] = None
                        num += self.global_state[name].numel()
                    else:
                        idx = self._partitions[name].subset(event % k)  # Eq. 8
                        indices[name] = idx
                        num += idx.numel()
                layers.append(li)
            elif (event + 1) % k == 0:  # whole layer, at the end of its interval
                for name in layer.params:
                    indices[name] = None
                    num += self.global_state[name].numel()
                layers.append(li)
        nbuf = sum(self.global_state[n].numel() for n in self.buffer_names)
        return SyncPlan(event, indices, self.buffer_names, tuple(layers), num, nbuf)

    def _repartition(self, layer_ids) -> None:
        if not self.partial:
            return
        for li in layer_ids:
            for name in self.layers[li].params:
                t = self.global_state[name]
                self._partitions[name] = CoordinatePartition(
                    t.numel(), self.intervals[li], self.partition_mode, self._gen, t.device
                )

    # --------------------------------------------------------------- aggregation
    def _reset_accumulators(self) -> None:
        self._sum: dict[str, torch.Tensor] = {}
        self._sq: dict[int, torch.Tensor] = {}
        self._fsum: torch.Tensor | None = None  # flat-API accumulators
        self._fsq: torch.Tensor | None = None
        self._fs1: torch.Tensor | None = None  # unweighted sum of (v - g), used by discrepancy_ref="mean"
        self._s1: dict[str, torch.Tensor] = {}
        self._fg: torch.Tensor | None = None
        self._weight = 0.0
        self._clients = 0

    @torch.no_grad()
    def receive(self, upload: StateDict, weight: float = 1.0) -> None:
        """Accumulate one client's upload for the current event.

        Args:
            upload: the output of ``plan().extract(local_state)``. A full local
                state dict is also accepted; the planned coordinates are taken
                from it.
            weight: aggregation weight, usually the client's sample count n_i
                (normalised to alpha_i = n_i / sum_j n_j at aggregation).
        """
        plan = self.plan()
        for li in plan.layers:
            sq = None
            for name in self.layers[li].params:
                idx = plan.indices[name]
                g = self.global_state[name].reshape(-1)
                if idx is not None:
                    g = g[idx]
                v = upload[name].to(g.device, g.dtype).reshape(-1)
                if v.numel() != g.numel():  # a full tensor was passed
                    v = v[idx]
                contrib = weight * v
                self._sum[name] = self._sum[name] + contrib if name in self._sum else contrib
                if self.discrepancy_ref == "mean":
                    w = v - g
                    self._s1[name] = self._s1[name] + w if name in self._s1 else w
                d = (v - g).pow(2).sum()
                sq = d if sq is None else sq + d
            self._sq[li] = self._sq[li] + sq if li in self._sq else sq
        for name in plan.buffers:
            v = upload[name].to(self.global_state[name].device, self.global_state[name].dtype)
            self._sum[name] = self._sum[name] + weight * v if name in self._sum else weight * v
        self._weight += weight
        self._clients += 1

    @torch.no_grad()
    def receive_flat(self, values: torch.Tensor, weight: float = 1.0,
                     buffers: StateDict | None = None) -> None:
        """Like :meth:`receive`, for a client model kept as one flat vector laid out
        like :attr:`flat`: ``values`` is ``client_flat[server.flat_index()]``.
        ``buffers`` supplies the client's buffers if the plan exchanges any.
        Do not mix with :meth:`receive` in the same event.
        """
        plan = self.plan()
        if self._sum and any(n in self._sum for n in self.param_names):
            raise RuntimeError("receive() and receive_flat() mixed in one event")
        idx = self.flat_index(plan)
        if self._fg is None:
            self._fg = self.flat[idx]
        v = values.to(self.flat.device, self.flat.dtype)
        dev2 = (v - self._fg).square_()
        if self._fsum is None:
            self._fsum, self._fsq = v * weight, dev2
            if self.discrepancy_ref == "mean":
                self._fs1 = v - self._fg
        else:
            self._fsum.add_(v, alpha=weight)
            self._fsq.add_(dev2)
            if self.discrepancy_ref == "mean":
                self._fs1.add_(v).sub_(self._fg)
        if plan.buffers:
            if buffers is None:
                raise ValueError("this event exchanges buffers; pass buffers=")
            for name in plan.buffers:
                b = buffers[name].to(self.global_state[name].device, self.global_state[name].dtype)
                self._sum[name] = self._sum[name] + weight * b if name in self._sum else weight * b
        self._weight += weight
        self._clients += 1

    @torch.no_grad()
    def aggregate(self) -> SyncPlan:
        """Apply the weighted average of the received coordinates (Eqs. 9-10),
        update discrepancy estimates, advance the event counter, and re-schedule
        intervals every ``schedule_every`` events.

        Returns:
            The plan of the event that was just aggregated, e.g. to
            :meth:`SyncPlan.merge` the result into persistent client models.
        """
        if self._clients == 0:
            raise RuntimeError("aggregate() called before any receive()")
        plan = self.plan()
        if self._fsum is not None:  # flat API
            fidx = self.flat_index(plan)
            segs = self._flat_cache[id(plan)][2]
            self.flat[fidx] = self._fsum / self._weight
            fsq = self._fsq
            if self.discrepancy_ref == "mean":  # sum_i ||w_i - mean(w)||^2 = sum w^2 - (sum w)^2 / n
                fsq = (fsq - self._fs1.square() / self._clients).clamp_(min=0)
            per_layer = torch.zeros(len(self.layers), dtype=fsq.dtype, device=fsq.device)
            per_layer.index_add_(0, segs, fsq)
            self._sq = {li: per_layer[li] for li in plan.layers}
        else:
            for name, idx in plan.indices.items():
                avg = self._sum[name] / self._weight
                g = self.global_state[name]
                if idx is None:
                    g.copy_(avg.view_as(g))
                else:
                    g.view(-1)[idx] = avg
            if self.discrepancy_ref == "mean":
                for li in plan.layers:
                    self._sq[li] = self._sq[li] - sum(
                        self._s1[n].square().sum() for n in self.layers[li].params
                    ) / self._clients
        for name in plan.buffers:
            self.global_state[name].copy_(self._sum[name] / self._weight)

        for li in plan.layers:
            count = sum(
                self.global_state[n].numel() if plan.indices[n] is None else plan.indices[n].numel()
                for n in self.layers[li].params
            )
            sq = self._sq[li] / self.intervals[li] if self.discrepancy_per_interval else self._sq[li]
            self.discrepancy.observe(li, sq, count * self._clients)

        self.comm.params_per_client += plan.num_params
        self.comm.params_total += plan.num_params * self._clients
        self.comm.buffers_total += plan.num_buffer_values * self._clients
        self.comm.events += 1

        self.event += 1
        self._plan = None
        self._reset_accumulators()
        if self.event % self.schedule_every == 0:
            self._schedule()
        return plan

    def _schedule(self) -> None:
        """Re-assign intervals from the discrepancy estimates (Alg. 1, lines 6-11)."""
        est = self.discrepancy.close_window()
        if not self.adaptive or all(e is None for e in est) or self.event <= self.schedule_after:
            return
        fill = max(e for e in est if e is not None)  # unseen layers count as high-discrepancy
        d = [fill if e is None else e for e in est]
        sizes = [layer.numel for layer in self.layers]
        rule = select_high_discrepancy_fedlama if self.selection == "fedlama" else select_high_discrepancy
        new = assign_intervals(rule(d, sizes, self.slowable), self.fast, self.slow)
        changed = [i for i, (a, b) in enumerate(zip(self.intervals, new)) if a != b]
        self.intervals = new
        if changed:
            self._repartition(changed)
            self.schedule_history.append((self.event, list(new)))

    # ------------------------------------------------------------------- helpers
    @property
    def model_numel(self) -> int:
        """Trainable parameters in the model (one FedAvg upload)."""
        return sum(layer.numel for layer in self.layers)

    def load_into(self, model: nn.Module) -> None:
        """Copy the global model into ``model``."""
        model.load_state_dict(self.global_state)
