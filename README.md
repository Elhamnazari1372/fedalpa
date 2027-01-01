# FedALPA

**Federated learning via adaptive layer-wise partial aggregation, in PyTorch.**

This repository implements FedALPA, introduced in:

> Elham Nazari and Mohammad Reza Ahmadzadeh.
> **FedALPA: Federated learning via adaptive layer-wise partial aggregation.**
> *Information Sciences*, 761 (2027) 124149.
> [doi:10.1016/j.ins.2026.124149](https://doi.org/10.1016/j.ins.2026.124149)

together with the three methods it builds on: FedAvg, Partial Model Averaging (PMA) and FedLAMA.

It has two parts:

- **`fedalpa`**, a small library (it needs only PyTorch) that adds FedAvg, PMA, FedLAMA or FedALPA aggregation to any federated training loop.
- **`benchmarks/`**, a single-GPU simulator that trains the four methods on CIFAR-10 under the same training setup and communication accounting.

---

## Contents

- [What FedALPA does](#what-fedalpa-does)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Methods](#methods)
- [How the library works](#how-the-library-works)
- [Running the benchmark](#running-the-benchmark)
- [Repository layout](#repository-layout)
- [Testing](#testing)
- [Citation](#citation)
- [Author](#author)
- [License](#license)

---

## What FedALPA does

FedAvg sends the whole model at every synchronisation, and treats every layer as if it needed the same amount of synchronisation. FedALPA changes both **where** and **how much** is synchronised:

1. **Layer-wise discrepancy.** The server estimates, for each layer, how far client models drift from the global model, per parameter.
2. **Adaptive intervals.** Layers that account for a large share of the total drift relative to their size get a short aggregation interval τ′. The other layers get φτ′. The intervals are re-assigned once per round.
3. **Coordinate-level partial aggregation.** A layer with interval φτ′ is split into φ disjoint coordinate subsets. At every synchronisation, clients upload one subset per layer, cycling through them, so the whole layer is averaged once every φτ′ steps without bursts of full-layer traffic.

Sending slow layers whole every φτ′ steps, instead of one subset at every synchronisation, gives FedLAMA's scheme. One interval shared by all layers, without adaptation, gives Partial Model Averaging. The library implements all four methods as configurations of one server.

## Installation

Requires Python ≥ 3.10 and PyTorch ≥ 2.1.

```bash
git clone https://github.com/Elhamnazari1372/fedalpa.git fedalpa
cd fedalpa

# library only
pip install -e .

# library + benchmark (torchvision, PyYAML, matplotlib) + test tools
pip install -e ".[bench,dev]"
```

For the benchmark, install a CUDA build of PyTorch first (see [pytorch.org](https://pytorch.org/get-started/locally/)). For example, with conda:

```bash
conda create -n fedalpa python=3.13
conda activate fedalpa
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[bench,dev]"
```

## Quickstart

The library works on ordinary `state_dict`s. You keep your own client training code.

```python
import fedalpa

server = fedalpa.fedalpa(model, phi=4)                 # tau' = 10 local steps, phi = 4

for rnd in range(num_rounds):
    clients = sample_clients()
    for client in clients:
        client.model.load_state_dict(server.global_state)
    for event in range(4):                              # phi synchronisations per round
        plan = server.plan()                            # which coordinates each layer sends now
        for client in clients:
            client.train(local_steps=10)                # your local SGD, tau' steps
            server.receive(plan.extract(client.model.state_dict()), weight=1.0)
        done = server.aggregate()                       # masked average + re-scheduling
        for client in clients:
            done.merge(client.model.state_dict(), server.global_state)

    print(rnd, server.comm.params_per_client / server.model_numel, "FedAvg rounds uploaded")
```

`plan.extract` returns only the coordinates scheduled for this event. A full state dict is also accepted by `receive`. `done.merge` copies the averaged coordinates into a client model and leaves the others untouched. `server.global_state` is the global model, and `server.load_into(model)` copies it into a model for evaluation.

## Methods

All methods are `fedalpa.LayerwisePartialServer` instances with different settings. Any keyword argument overrides a preset's defaults.

| Function | Method | Coordinates sent | Intervals (events) | Call `aggregate()` every |
|---|---|---|---|---|
| `fedalpa.fedavg(model)` | FedAvg [1] | whole model | 1 | round |
| `fedalpa.pma(model, tau)` | Partial Model Averaging [2] | 1/τ of every layer | τ for all layers | local step |
| `fedalpa.fedlama(model, phi)` | FedLAMA [3] | whole layers, when due | {1, φ}, adaptive | τ′ local steps |
| `fedalpa.fedalpa(model, phi)` | **FedALPA** [4] | 1/τ_l of every layer | {1, φ}, adaptive | τ′ local steps |

FedLAMA and FedALPA share these defaults:

| Setting | Default | Meaning |
|---|---|---|
| `grouping` | `"tensor"` | every parameter tensor is a schedulable layer |
| `slowable` | `fedalpa.kernels_only(model)` | only convolution and linear weights can get the slow interval |
| `schedule_every` | φ | intervals are re-assigned once per round |
| `schedule_after` | 6 | all layers stay fast for the first 6 events |
| `discrepancy_per_interval` | `True` | a layer's squared deviation is divided by its interval |

They differ in how layers are chosen:

| | FedLAMA | FedALPA |
|---|---|---|
| Layer sent | whole, every φ events when slow | 1/φ of its coordinates every event when slow |
| Discrepancy measured against | the mean of the clients' uploads | the global model the clients started from |
| Selection rule | `select_high_discrepancy_fedlama` | `select_high_discrepancy` (FedALPA Eqs. 3–6) |

The FedLAMA settings follow the [FedLAMA reference implementation](https://github.com/LMLS-Lab/FedLAMA) (TensorFlow); this repository reimplements them in PyTorch.

## How the library works

**Aggregation events.** Time is counted in calls to `aggregate()`. Intervals are in events, so the number of local steps per event sets their meaning: for FedLAMA and FedALPA an event is τ′ local steps and φ events make a round; for PMA an event is one local step.

**Layers.** `grouping="tensor"` makes each parameter tensor its own layer, `grouping="module"` puts all parameters of one module in one layer, and a function can map parameter names to layer names.

**Partitions.** Coordinate subsets are random (`partition="random"`, seeded by `seed`) or contiguous blocks (`partition="contiguous"`). Subset sizes differ by at most one. A layer is re-partitioned only when its interval changes.

**Discrepancy.** Discrepancy is estimated from the coordinates clients upload, pooled over each scheduling window. It needs no extra communication.

**Buffers.** Floating-point buffers such as BatchNorm running statistics are averaged in every event when `sync_buffers=True` (the default). They are counted in `server.comm.buffers_total`, separately from parameters.

**Communication accounting.**

| Counter | Meaning |
|---|---|
| `server.comm.params_per_client` | parameters uploaded by one participating client, summed over events |
| `server.comm.params_total` | the same, summed over all participating clients |
| `server.model_numel` | size of one full model upload |

**Flat API.** For speed, the global model's parameters are also kept in one flat vector, `server.flat`. `server.flat_index()` gives the positions exchanged in the current event, and `server.receive_flat(values, weight)` accepts a client's values at those positions.

## Running the benchmark

The benchmark keeps CIFAR-10 on the GPU, augments on the GPU, and captures each local SGD step in a CUDA graph. Its training setup follows the FedLAMA reference implementation: 128 clients with its Dirichlet(0.1) partition, 25% participation, a ResNet-20 with projection shortcuts, 10,000 local SGD steps of batch 32, SGD with momentum 0.9, and a step learning-rate decay at 50% and 75% of training.

**1. Client partition.** The configs use the 128-client partition shipped with the FedLAMA repository, converted to torchvision indices:

```bash
git clone https://github.com/LMLS-Lab/FedLAMA
pip install tensorflow-cpu tensorflow-datasets     # only for this step
python -m benchmarks.fedlama_partition --fedlama-dir FedLAMA
```

This writes `data/partitions/cifar10_fedlama.npz`. To use a freshly drawn Dirichlet split instead, add `partition=dirichlet alpha=0.1` to any command below.

**2. Train.**

```bash
python -m benchmarks.run --config benchmarks/configs/cifar10_fedavg.yaml  name=c10_fedavg
python -m benchmarks.run --config benchmarks/configs/cifar10_pma.yaml     name=c10_pma
python -m benchmarks.run --config benchmarks/configs/cifar10_fedlama.yaml name=c10_fedlama
python -m benchmarks.run --config benchmarks/configs/cifar10_fedalpa.yaml name=c10_fedalpa

# any config field can be overridden as key=value
python -m benchmarks.run --config benchmarks/configs/cifar10_fedalpa.yaml phi=2 seed=1 name=c10_fedalpa_phi2_s1
```

| Config | Method settings |
|---|---|
| `cifar10_fedavg.yaml` | averaging every 10 local steps, lr 0.4 |
| `cifar10_pma.yaml` | τ = 11: 1/11 of the model every local step, whole model every 110 steps, lr 0.2 |
| `cifar10_fedlama.yaml` | τ′ = 10, φ = 4, lr 0.2 |
| `cifar10_fedalpa.yaml` | τ′ = 10, φ = 4, lr 0.2 |

Each run writes `benchmarks/results/<name>/`:

| File | Contents |
|---|---|
| `config.json` | the full configuration |
| `metrics.jsonl` | one line per evaluation: test accuracy of the global model, cumulative communication, fraction of parameters in fast layers, and the optional evaluations below |
| `summary.json` | best and final accuracy, total communication, last interval assignments |
| `model.pt` | the final global model |

Optional evaluations: `eval_slots=n` also evaluates n clients' local models after every event and logs the best; `eval_avg_every_steps=s` evaluates the average of the participating clients' models every s local steps.

**3. Compare** at equal rounds and at matched fractions of a reference run's communication:

```bash
python -m benchmarks.analyze --runs "benchmarks/results/c10_*" --reference c10_fedavg \
    --budgets 0.25,0.5,1.0 --plot benchmarks/results/c10.png
```

## Repository layout

```
src/fedalpa/            the library
  server.py             LayerwisePartialServer, SyncPlan, CommCounter
  presets.py            fedavg, pma, fedlama, fedalpa
  scheduling.py         high-discrepancy layer selection
  partition.py          coordinate subsets
  discrepancy.py        layer discrepancy estimation
  layers.py             grouping parameters into layers
benchmarks/             CIFAR-10 simulator (not part of the installed package)
  run.py                command-line entry point
  sim.py                federated simulation loop
  trainer.py            CUDA-graph local SGD
  data.py               GPU datasets, Dirichlet and pathological partitions
  models.py             ResNet-20 models
  fedlama_partition.py  conversion of the FedLAMA client partition
  analyze.py            tables and plots
  configs/              one config per method
tests/                  unit tests for the library
```

## Testing

```bash
pytest
```

The tests check, among other things, that:
- the worked example of the FedALPA paper (Sec. 3.3) selects the right layer;
- PMA and FedALPA synchronise every coordinate exactly once per cycle;
- FedAvg equals a weighted average;
- FedLAMA's slow layers synchronise every φ events;
- the layer that drifts is the one scheduled as fast;
- the flat and dictionary APIs give identical results.

## Citation

If you use this code, please cite the FedALPA paper:

```bibtex
@article{nazari2027fedalpa,
  title   = {{FedALPA}: Federated learning via adaptive layer-wise partial aggregation},
  author  = {Nazari, Elham and Ahmadzadeh, Mohammad Reza},
  journal = {Information Sciences},
  volume  = {761},
  pages   = {124149},
  year    = {2027},
  doi     = {10.1016/j.ins.2026.124149}
}
```

GitHub's "Cite this repository" button uses [CITATION.cff](CITATION.cff).

The other methods implemented here:

1. **FedAvg.** H. Brendan McMahan, Eider Moore, Daniel Ramage, Seth Hampson and Blaise Agüera y Arcas. Communication-efficient learning of deep networks from decentralized data. *AISTATS*, 2017.
2. **Partial Model Averaging.** Sunwoo Lee, Anit Kumar Sahu, Chaoyang He and Salman Avestimehr. Partial model averaging in federated learning: performance guarantees and benefits. *arXiv:2201.03789*, 2022.
3. **FedLAMA.** Sunwoo Lee, Tuo Zhang and Salman Avestimehr. Layer-wise adaptive model aggregation for scalable federated learning. *AAAI*, 2023. Reference implementation: [github.com/LMLS-Lab/FedLAMA](https://github.com/LMLS-Lab/FedLAMA).
4. **FedALPA.** Nazari and Ahmadzadeh, above.

```bibtex
@inproceedings{mcmahan2017fedavg,
  title     = {Communication-Efficient Learning of Deep Networks from Decentralized Data},
  author    = {McMahan, H. Brendan and Moore, Eider and Ramage, Daniel and Hampson, Seth and Ag{\"u}era y Arcas, Blaise},
  booktitle = {Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {54},
  pages     = {1273--1282},
  year      = {2017}
}

@article{lee2022pma,
  title   = {Partial Model Averaging in Federated Learning: Performance Guarantees and Benefits},
  author  = {Lee, Sunwoo and Sahu, Anit Kumar and He, Chaoyang and Avestimehr, Salman},
  journal = {arXiv preprint arXiv:2201.03789},
  year    = {2022}
}

@inproceedings{lee2023fedlama,
  title     = {Layer-Wise Adaptive Model Aggregation for Scalable Federated Learning},
  author    = {Lee, Sunwoo and Zhang, Tuo and Avestimehr, Salman},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {37},
  pages     = {8491--8499},
  year      = {2023}
}
```

## Author

Elham Nazari

## License

[MIT](LICENSE)
