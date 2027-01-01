"""Federated simulation on one GPU, built on the ``fedalpa`` library.

Each client-sampling round:

1. Sample ``participation * num_clients`` clients. Each starts from the global model.
2. Split the round's ``local_steps`` SGD steps into aggregation events of
   ``sync_every`` steps (default: ``local_steps / phi`` for FedLAMA and FedALPA,
   ``local_steps`` otherwise). After each event the server averages the planned
   coordinates and every selected client takes the averaged values.
3. With ``round_end_sync``, average the whole model at the end of the round.

``total_steps`` fixes the training budget in local steps; ``rounds`` is then
``total_steps / local_steps``.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import fedalpa

from .data import ClientSampler, dirichlet_partition, load_cifar, load_or_make_partition, pathological_partition
from .models import build_model
from .trainer import GraphedSGDTrainer


@dataclass
class Config:
    name: str = "debug"
    out_dir: str = "benchmarks/results"
    # data
    dataset: str = "cifar10"
    data_root: str = "data"
    partition: str = "dirichlet"  # dirichlet | pathological | file
    partition_file: str | None = None  # for partition=file: .npz with arrays c0, c1, ... of train indices
    alpha: float = 0.1
    classes_per_client: int = 2
    num_clients: int = 128
    partition_seed: int = 0
    # model
    model: str = "resnet20"  # resnet20 | resnet20_tf
    augment: bool = True  # random crop (padding 4) and horizontal flip
    # method
    method: str = "fedalpa"  # fedavg | pma | fedlama | fedalpa
    phi: int = 4
    pma_tau: int = 10
    # training
    rounds: int = 1000
    total_steps: int | None = None  # if set, rounds = total_steps // local_steps
    local_steps: int = 40  # local SGD steps per round
    sync_every: int | None = None  # local steps per aggregation event
    round_end_sync: bool = False  # average the whole model at the end of every round
    participation: float = 0.25
    weighting: str = "size"  # size: weight clients by sample count | uniform
    momentum_state: str = "reset"  # reset: fresh momentum every round | slot: one optimizer per participation slot
    bn_state: str = "average"  # average: clients start from averaged BN statistics | slot: per participation slot
    batch_size: int = 32
    lr: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 1e-4
    wd_mode: str = "all"  # all | tf: conv/linear weights and the classifier bias only
    lr_schedule: str = "cosine"  # cosine | step | const
    step_milestones: list = field(default_factory=lambda: [0.5, 0.75])
    warmup_rounds: int = 20
    warmup_steps: int | None = None  # overrides warmup_rounds
    # evaluation
    eval_every: int = 10  # rounds
    eval_every_steps: int | None = None  # overrides eval_every
    eval_slots: int = 0  # also evaluate this many clients' local models after every event; log the max
    eval_avg_every_steps: int = 0  # also evaluate the average of the selected clients' models this often
    # misc
    seed: int = 0
    amp: bool = False
    cuda_graph: bool = True
    device: str = "cuda"


def lr_at(cfg: Config, r: int) -> float:
    """Learning rate for round ``r``, scheduled in local steps."""
    s, total = r * cfg.local_steps, cfg.rounds * cfg.local_steps
    warm = cfg.warmup_steps if cfg.warmup_steps is not None else cfg.warmup_rounds * cfg.local_steps
    if s < warm:
        return cfg.lr * min(1.0, (s + cfg.local_steps) / warm)
    t = (s - warm) / max(1, total - warm)
    if cfg.lr_schedule == "cosine":
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * t))
    if cfg.lr_schedule == "step":
        return cfg.lr * 0.1 ** sum(t >= m for m in cfg.step_milestones)
    return cfg.lr


def make_server(cfg: Config, model) -> fedalpa.LayerwisePartialServer:
    # BatchNorm statistics are averaged by the simulator once per round, not by the server.
    kw = dict(seed=cfg.seed, sync_buffers=False)
    if cfg.method == "fedavg":
        return fedalpa.fedavg(model, **kw)
    if cfg.method == "pma":
        return fedalpa.pma(model, tau=cfg.pma_tau, **kw)
    if cfg.method == "fedlama":
        return fedalpa.fedlama(model, phi=cfg.phi, **kw)
    if cfg.method == "fedalpa":
        return fedalpa.fedalpa(model, phi=cfg.phi, **kw)
    raise ValueError(f"unknown method {cfg.method!r}")


def events_per_round(cfg: Config) -> int:
    if cfg.sync_every:
        sync = cfg.sync_every
    elif cfg.method in ("fedlama", "fedalpa"):
        if cfg.local_steps % cfg.phi:
            raise ValueError("local_steps must be divisible by phi")
        sync = cfg.local_steps // cfg.phi
    else:
        sync = cfg.local_steps
    if cfg.local_steps % sync:
        raise ValueError("local_steps must be divisible by sync_every")
    return cfg.local_steps // sync


@torch.no_grad()
def evaluate(model, ds, amp: bool, bs: int = 2000) -> tuple[float, float]:
    model.eval()
    correct, loss = 0, 0.0
    for i in range(0, ds.n, bs):
        idx = torch.arange(i, min(i + bs, ds.n), device=ds.device)
        x, y = ds.batch(idx)
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            out = model(x)
        loss += F.cross_entropy(out.float(), y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
    return correct / ds.n, loss / ds.n


def load_partition(cfg: Config, labels: np.ndarray) -> list[np.ndarray]:
    if cfg.partition == "file":
        z = np.load(cfg.partition_file)
        parts = [z[f"c{i}"] for i in range(len(z.files))]
        if len(parts) != cfg.num_clients:
            raise ValueError(f"{cfg.partition_file} has {len(parts)} clients, expected {cfg.num_clients}")
        return parts
    if cfg.partition == "dirichlet":
        tag = f"{cfg.dataset}_dir{cfg.alpha}_m{cfg.num_clients}_s{cfg.partition_seed}"
        make = lambda: dirichlet_partition(labels, cfg.num_clients, cfg.alpha, cfg.partition_seed)
    elif cfg.partition == "pathological":
        tag = f"{cfg.dataset}_path{cfg.classes_per_client}_m{cfg.num_clients}_s{cfg.partition_seed}"
        make = lambda: pathological_partition(labels, cfg.num_clients, cfg.classes_per_client, cfg.partition_seed)
    else:
        raise ValueError(f"unknown partition {cfg.partition!r}")
    return load_or_make_partition(Path(cfg.data_root) / "partitions" / f"{tag}.npz", make)


def run(cfg: Config) -> dict:
    if cfg.total_steps:
        if cfg.total_steps % cfg.local_steps:
            raise ValueError("total_steps must be divisible by local_steps")
        cfg.rounds = cfg.total_steps // cfg.local_steps
    if cfg.eval_every_steps:
        cfg.eval_every = max(1, cfg.eval_every_steps // cfg.local_steps)
    torch.manual_seed(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)
    dev = torch.device(cfg.device)
    out = Path(cfg.out_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    train, test, labels = load_cifar(cfg.dataset, cfg.data_root, dev, augment=cfg.augment)
    parts = load_partition(cfg, labels)
    weights = [1.0] * len(parts) if cfg.weighting == "uniform" else [float(len(p)) for p in parts]
    gen = torch.Generator().manual_seed(cfg.seed)
    samplers = [ClientSampler(p, cfg.batch_size, dev, gen) for p in parts]

    model = build_model(cfg.model, int(labels.max()) + 1).to(dev)
    n_events = events_per_round(cfg)
    server = make_server(cfg, model)
    torch.backends.cudnn.benchmark = True
    wd_mask = None
    if cfg.wd_mode == "tf":
        wd_mask = [p.dim() > 1 or n == "fc.bias" for n, p in model.named_parameters() if p.requires_grad]
    trainer = GraphedSGDTrainer(model, train.x.shape[1:2] + (train.size, train.size), cfg.batch_size,
                                cfg.momentum, cfg.weight_decay, cfg.amp, cfg.cuda_graph, wd_mask=wd_mask)

    # Client models are flat vectors laid out like server.flat, plus their buffers.
    pnames, numels = list(server.param_names), list(server.param_numels)
    sd = model.state_dict()
    shapes = [sd[n].shape for n in pnames]
    model_params = [sd[n] for n in pnames]
    bnames = [n for n in sd if n not in set(pnames)]
    float_bnames = [n for n in bnames if sd[n].is_floating_point()]
    model_bufs = [sd[n] for n in bnames]
    steps_per_event = cfg.local_steps // n_events
    k = max(1, round(cfg.participation * cfg.num_clients))
    slot_momenta: dict[int, list[torch.Tensor]] = {}
    slot_bufs: dict[int, dict[str, torch.Tensor]] = {}
    eval_ids = list(range(0, k, max(1, k // cfg.eval_slots)))[: cfg.eval_slots] if cfg.eval_slots else []
    best, best_slots, acc_slots, best_avg, acc_avg = 0.0, 0.0, None, 0.0, None
    log_f = (out / "metrics.jsonl").open("w")
    t0 = time.time()

    def eval_client_average(selected) -> float:
        tot = float(sum(weights[c] for c in selected))
        avg = sum(flats[c] * (weights[c] / tot) for c in selected)
        torch._foreach_copy_(model_params, [v.view(sh) for v, sh in zip(avg.split(numels), shapes)])
        for n, t in zip(bnames, model_bufs):
            if n in float_bnames:
                t.copy_(sum(bufs[c][n] * (weights[c] / tot) for c in selected))
        return evaluate(model, test, cfg.amp)[0]

    def eval_slot_models(selected) -> float:
        acc = 0.0
        for j in eval_ids:
            c = selected[j]
            torch._foreach_copy_(model_params, pviews[c])
            torch._foreach_copy_(model_bufs, [bufs[c][n] for n in bnames])
            acc = max(acc, evaluate(model, test, cfg.amp)[0])
        return acc

    for r in range(cfg.rounds):
        lr = lr_at(cfg, r)
        trainer.set_lr(lr)
        selected = np.sort(np_rng.choice(cfg.num_clients, k, replace=False))
        flats, bufs, pviews = {}, {}, {}
        for j, c in enumerate(selected):
            b0 = slot_bufs[j] if cfg.bn_state == "slot" and j in slot_bufs else \
                {n: server.global_state[n] for n in bnames}
            flats[c] = server.flat.clone()
            bufs[c] = {n: t.clone() for n, t in b0.items()}
            pviews[c] = [v.view(sh) for v, sh in zip(flats[c].split(numels), shapes)]
        momenta = slot_momenta if cfg.momentum_state == "slot" else {}
        for e in range(n_events):
            plan = server.plan()
            idx = server.flat_index(plan)
            for j, c in enumerate(selected):
                torch._foreach_copy_(model_params, pviews[c])
                torch._foreach_copy_(model_bufs, [bufs[c][n] for n in bnames])
                if j in momenta:
                    trainer.set_momentum(momenta[j])
                else:
                    trainer.reset_momentum()
                for _ in range(steps_per_event):
                    trainer.step(*train.batch(samplers[c].next()))
                torch._foreach_copy_(pviews[c], model_params)
                torch._foreach_copy_([bufs[c][n] for n in bnames], model_bufs)
                if n_events > 1 or cfg.momentum_state == "slot":
                    if j in momenta:
                        torch._foreach_copy_(momenta[j], trainer.bufs)
                    else:
                        momenta[j] = trainer.get_momentum()
                server.receive_flat(flats[c][idx], weight=weights[c])
            server.aggregate()
            last = e == n_events - 1
            if last:
                tot = float(sum(weights[c] for c in selected))
                for n in float_bnames:
                    server.global_state[n].copy_(sum(bufs[c][n] * (weights[c] / tot) for c in selected))
                if cfg.round_end_sync:
                    server.flat.copy_(sum(flats[c] * (weights[c] / tot) for c in selected))
                    server.comm.params_per_client += server.model_numel
            if not last or eval_ids:
                gvals = server.flat[idx]
                for c in selected:
                    flats[c][idx] = gvals
            if eval_ids:
                acc_slots = eval_slot_models(selected)
                best_slots = max(best_slots, acc_slots)
            if cfg.eval_avg_every_steps and ((e + 1) * steps_per_event) % cfg.eval_avg_every_steps == 0:
                acc_avg = eval_client_average(selected)
                best_avg = max(best_avg, acc_avg)
        if cfg.bn_state == "slot":
            for j, c in enumerate(selected):
                slot_bufs[j] = bufs[c]

        if (r + 1) % cfg.eval_every == 0 or r + 1 == cfg.rounds:
            server.load_into(model)
            acc, test_loss = evaluate(model, test, cfg.amp)
            best = max(best, acc)
            fast_frac = sum(l.numel for l, i in zip(server.layers, server.intervals) if i == server.fast) \
                / server.model_numel
            rec = dict(
                round=r + 1, acc=acc, best_acc=best, test_loss=test_loss, lr=lr,
                comm_params=server.comm.params_per_client,
                comm_fedavg_rounds=server.comm.params_per_client / server.model_numel,
                fast_param_frac=fast_frac, elapsed_s=round(time.time() - t0, 1),
                acc_slots=acc_slots, best_acc_slots=best_slots if eval_ids else None,
                acc_avg=acc_avg, best_acc_avg=best_avg if cfg.eval_avg_every_steps else None,
            )
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(f"[{cfg.name}] round {r + 1:4d}  acc {acc:.4f}  best {best:.4f}  "
                  f"comm {rec['comm_fedavg_rounds']:.1f} FedAvg-rounds  fast {fast_frac:.2f}  "
                  + (f"slots {acc_slots:.4f} best {best_slots:.4f}  " if eval_ids else "")
                  + (f"avg {acc_avg:.4f} best {best_avg:.4f}  " if cfg.eval_avg_every_steps else "")
                  + f"{rec['elapsed_s']:.0f}s", flush=True)

    server.load_into(model)
    torch.save(model.state_dict(), out / "model.pt")
    summary = dict(name=cfg.name, method=cfg.method, best_acc=best, final_acc=acc,
                   best_acc_slots=best_slots if eval_ids else None, final_acc_slots=acc_slots,
                   best_acc_avg=best_avg if cfg.eval_avg_every_steps else None, final_acc_avg=acc_avg,
                   comm_params=server.comm.params_per_client,
                   comm_fedavg_rounds=server.comm.params_per_client / server.model_numel,
                   schedule_history=server.schedule_history[-5:], elapsed_s=round(time.time() - t0, 1))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log_f.close()
    return summary
