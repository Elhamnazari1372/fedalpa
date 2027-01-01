import pytest
import torch
from torch import nn

import fedalpa
from fedalpa import CoordinatePartition, select_high_discrepancy, select_high_discrepancy_fedlama


class TwoLayer(nn.Module):
    """Six parameter tensors: a.weight, a.bias, b.weight, b.bias, bn.weight, bn.bias."""

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 16)
        self.b = nn.Linear(16, 4)
        self.bn = nn.BatchNorm1d(4)


A_W, A_B, B_W, B_B, BN_W, BN_B = range(6)


def random_state(server, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: v + scale * torch.randn(v.shape, generator=g) if v.is_floating_point() else v
            for k, v in server.global_state.items()}


def drift_only(server, name, scale=5.0):
    st = {k: v.clone() for k, v in server.global_state.items()}
    st[name] += scale * torch.randn_like(st[name])
    return st


# ---------------------------------------------------------------- partition
@pytest.mark.parametrize("mode", ["random", "contiguous"])
@pytest.mark.parametrize("numel,k", [(100, 10), (101, 7), (5, 8), (1, 1)])
def test_partition_disjoint_cover(mode, numel, k):
    p = CoordinatePartition(numel, k, mode, torch.Generator().manual_seed(0))
    subsets = [p.subset(r) for r in range(k)]
    allidx = torch.cat(subsets)
    assert allidx.numel() == numel
    assert torch.equal(allidx.sort().values, torch.arange(numel))
    sizes = [s.numel() for s in subsets]
    assert max(sizes) - min(sizes) <= 1


def test_grouping():
    tensor = fedalpa.group_parameters(TwoLayer(), "tensor")
    assert [l.name for l in tensor] == ["a.weight", "a.bias", "b.weight", "b.bias", "bn.weight", "bn.bias"]
    module = fedalpa.group_parameters(TwoLayer(), "module")
    assert [l.name for l in module] == ["a", "b", "bn"]
    assert module[0].numel == 8 * 16 + 16


# --------------------------------------------------------------- scheduling
def test_fedalpa_rule_worked_example():
    # Sec. 3.3: d = (0.1, 0.3, 0.6), sizes (100, 200, 300): only the third layer is high-discrepancy.
    assert select_high_discrepancy([0.1, 0.3, 0.6], [100, 200, 300]) == [False, False, True]
    assert select_high_discrepancy([0.6, 0.1, 0.3], [300, 100, 200]) == [True, False, False]


def test_fedalpa_rule_edge_cases():
    assert select_high_discrepancy([0.0, 0.0], [10, 10]) == [True, True]
    assert select_high_discrepancy([0.1, 0.3, 0.6], [100, 200, 300], [False, True, True]) == [True, False, True]


def test_fedlama_rule_adds_crossing_layer_and_skips_unslowable():
    d, sizes = [1.0, 2.0, 3.0, 10.0], [10, 10, 10, 10]
    # Weighted 10, 20, 30, 100 (total 160). Ascending: delta 0.0625 vs 1 - lambda 0.75,
    # 0.1875 vs 0.5, 0.375 vs 0.25: the third layer crosses and is still slow.
    assert select_high_discrepancy_fedlama(d, sizes) == [False, False, False, True]
    assert select_high_discrepancy(d, sizes) == [False, False, True, True]
    # Unslowable layers stay fast but count in the delta normaliser.
    assert select_high_discrepancy_fedlama(d, sizes, [False, True, True, True]) == [True, False, False, False]


# ------------------------------------------------------------------ presets
def test_preset_defaults():
    model = TwoLayer()
    alpa, lama = fedalpa.fedalpa(model), fedalpa.fedlama(model)
    for s in (alpa, lama):
        assert (s.fast, s.slow, s.schedule_every, s.schedule_after) == (1, 4, 4, 6)
        assert len(s.layers) == 6
        assert s.slowable == [True, False, True, False, False, False]
        assert s.discrepancy_per_interval
    assert alpa.partial and alpa.discrepancy_ref == "start" and alpa.selection == "fedalpa"
    assert not lama.partial and lama.discrepancy_ref == "mean" and lama.selection == "fedlama"
    assert set(fedalpa.PRESETS) == {"fedavg", "pma", "fedlama", "fedalpa"}


def test_fedavg_is_weighted_average():
    server = fedalpa.fedavg(TwoLayer())
    s1, s2 = random_state(server, seed=1), random_state(server, seed=2)
    plan = server.plan()
    server.receive(plan.extract(s1), weight=1)
    server.receive(plan.extract(s2), weight=3)
    server.aggregate()
    for k in s1:
        if s1[k].is_floating_point():
            torch.testing.assert_close(server.global_state[k], 0.25 * s1[k] + 0.75 * s2[k])
    assert server.comm.params_per_client == server.model_numel


def test_pma_covers_each_coordinate_once_per_cycle():
    tau = 5
    server = fedalpa.pma(TwoLayer(), tau=tau, sync_buffers=False)
    times_changed = {k: torch.zeros(v.shape) for k, v in server.global_state.items()}
    for e in range(tau):
        before = {k: v.clone() for k, v in server.global_state.items()}
        server.receive(server.plan().extract(random_state(server, seed=10 + e)))
        server.aggregate()
        for k in before:
            times_changed[k] += (server.global_state[k] != before[k]).float()
    for name in server.param_names:
        assert torch.all(times_changed[name] == 1), name
    assert server.comm.params_per_client == server.model_numel


def test_fedlama_slow_layers_only_every_phi_events():
    phi = 3
    server = fedalpa.fedlama(TwoLayer(), phi=phi, adaptive=False)
    server.intervals = [1, 1, phi, phi, 1, 1]
    synced_b = []
    for _ in range(2 * phi):
        plan = server.plan()
        synced_b.append(B_W in plan.layers)
        assert A_W in plan.layers
        server.receive(plan.extract(random_state(server)))
        server.aggregate()
    assert synced_b == [False, False, True, False, False, True]


def test_fedalpa_covers_every_coordinate_each_round():
    phi = 4
    server = fedalpa.fedalpa(TwoLayer(), phi=phi, adaptive=False, sync_buffers=False)
    server.intervals = [1, 1, phi, phi, 1, 1]
    server._repartition(range(6))
    for rnd in range(2):
        changed = {k: torch.zeros(v.shape) for k, v in server.global_state.items()}
        for e in range(phi):
            before = {k: v.clone() for k, v in server.global_state.items()}
            server.receive(server.plan().extract(random_state(server, seed=50 + 10 * rnd + e)))
            server.aggregate()
            for k in before:
                changed[k] += (server.global_state[k] != before[k]).float()
        for li in (B_W, B_B):
            name = server.layers[li].name
            assert torch.all(changed[name] == 1), name
        for li in (A_W, A_B, BN_W, BN_B):
            name = server.layers[li].name
            assert torch.all(changed[name] == phi), name


def test_discrepancy_per_interval_divides_by_interval():
    model = TwoLayer()
    kw = dict(phi=2, adaptive=False, sync_buffers=False, discrepancy_ref="start")
    raw = fedalpa.fedlama(model, discrepancy_per_interval=False, **kw)
    norm = fedalpa.fedlama(model, **kw)
    for s in (raw, norm):
        s.intervals = [1, 1, 2, 2, 1, 1]
    for e in range(2):
        st = random_state(raw, seed=e)
        for s in (raw, norm):
            s.receive(s.plan().extract(st))
            s.aggregate()
    er, en = raw.discrepancy.close_window(), norm.discrepancy.close_window()
    assert en[A_W] == pytest.approx(er[A_W])
    assert en[B_W] == pytest.approx(er[B_W] / 2)


@pytest.mark.parametrize("flat", [False, True])
def test_discrepancy_ref_mean_is_spread_around_client_mean(flat):
    server = fedalpa.fedavg(TwoLayer(), sync_buffers=False, discrepancy_ref="mean")
    g = {k: v.clone() for k, v in server.global_state.items()}
    s1 = {k: v + 3.0 + 0.5 for k, v in g.items()}
    s2 = {k: v + 3.0 - 0.5 for k, v in g.items()}
    for st in (s1, s2):
        if flat:
            vec = torch.cat([st[n].reshape(-1) for n in server.param_names])
            server.receive_flat(vec[server.flat_index()], weight=1.0)
        else:
            server.receive(server.plan().extract(st), weight=1.0)
    server.aggregate()
    # Each client is 0.5 from the mean in every coordinate; the shared +3.0 does not count.
    assert server.discrepancy.close_window() == pytest.approx([0.25] * len(server.layers))


def test_adaptive_schedule_picks_drifting_layer():
    def run(**kw):
        server = fedalpa.fedalpa(TwoLayer(), phi=4, sync_buffers=False, **kw)
        history = []
        for _ in range(8):
            plan = server.plan()
            for _c in range(4):
                server.receive(plan.extract(drift_only(server, "b.weight")))
            server.aggregate()
            history.append(list(server.intervals))
        return history

    h = run(schedule_after=0, slowable=None)
    assert h[3] == [4, 4, 1, 4, 4, 4]
    # Default: only kernels can be slowed, and no re-assignment until after event 6.
    h = run()
    assert h[3] == [1] * 6
    assert h[7] == [4, 1, 1, 1, 1, 1]


# ------------------------------------------------------------------ flat API
@pytest.mark.parametrize("make", [
    lambda m: fedalpa.fedalpa(m, phi=3, seed=1, schedule_after=0),
    lambda m: fedalpa.fedlama(m, phi=2, seed=1, schedule_after=0),
    lambda m: fedalpa.pma(m, tau=3, seed=1),
    lambda m: fedalpa.fedavg(m),
])
def test_flat_api_matches_dict_api(make):
    torch.manual_seed(0)
    model = TwoLayer()
    a, b = make(model), make(model)
    for e in range(13):
        pa = a.plan()
        idx = b.flat_index()
        for c in range(3):
            st = random_state(a, scale=0.1 * (c + 1), seed=100 * e + c)
            if c == 2:
                st["b.weight"] = st["b.weight"] + 2.0
            a.receive(pa.extract(st), weight=c + 1)
            flat = torch.cat([st[n].reshape(-1) for n in b.param_names])
            b.receive_flat(flat[idx], weight=c + 1, buffers=st)
        a.aggregate()
        b.aggregate()
    for k in a.global_state:
        torch.testing.assert_close(a.global_state[k], b.global_state[k])
    assert a.intervals == b.intervals and a.schedule_history == b.schedule_history
    assert a.comm == b.comm


# ------------------------------------------------------------ plans and merge
def test_merge_only_touches_synced_coordinates():
    server = fedalpa.pma(TwoLayer(), tau=4, sync_buffers=False)
    plan = server.plan()
    server.receive(plan.extract(random_state(server, seed=5)))
    server.aggregate()
    local = random_state(server, seed=6)
    before = {k: v.clone() for k, v in local.items()}
    plan.merge(local, server.global_state)
    for name, idx in plan.indices.items():
        changed = (local[name] != before[name]).reshape(-1).nonzero().squeeze(-1)
        assert set(changed.tolist()) <= set(idx.tolist())
        torch.testing.assert_close(local[name].reshape(-1)[idx], server.global_state[name].reshape(-1)[idx])


def test_channels_last_states():
    conv = nn.Sequential(nn.Conv2d(3, 8, 3), nn.Conv2d(8, 4, 3)).to(memory_format=torch.channels_last)
    server = fedalpa.pma(conv, tau=3)
    local = {k: v.clone() + 1.0 for k, v in conv.state_dict().items()}
    plan = server.plan()
    server.receive(plan.extract(local))
    server.aggregate()
    target = {k: v.clone() for k, v in conv.state_dict().items()}
    plan.merge(target, server.global_state)
    for name, idx in plan.indices.items():
        torch.testing.assert_close(target[name].reshape(-1)[idx], local[name].reshape(-1)[idx])


def test_full_state_upload_accepted():
    server = fedalpa.pma(TwoLayer(), tau=3)
    s2 = fedalpa.pma(TwoLayer(), tau=3)
    s2.global_state = {k: v.clone() for k, v in server.global_state.items()}
    st = random_state(server, seed=7)
    server.receive(st)
    s2.receive(s2.plan().extract(st))
    server.aggregate()
    s2.aggregate()
    for k in st:
        torch.testing.assert_close(server.global_state[k], s2.global_state[k])
