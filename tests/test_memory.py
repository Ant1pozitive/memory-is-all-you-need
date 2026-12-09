import copy
import torch

from config import cfg as global_cfg
from model.memory_bank import MultiHeadMemoryBank


def tiny_cfg():
    c = copy.deepcopy(global_cfg)
    c.device = "cpu"
    c.memory.stm_slots = 8
    c.memory.ltm_slots = 12
    c.memory.dim = 16
    c.memory.heads = 2
    c.memory.topk = 3
    c.memory.bottleneck_dim = 8
    c.memory.synthesis_heads = 4
    c.memory.n_synthesis_layers = 1
    c.memory.use_context_metric = True
    c.memory.use_uncertainty_aware_read = True
    c.memory.use_hebbian_graph = True
    return c


def make_bank():
    c = tiny_cfg()
    return MultiHeadMemoryBank(
        num_slots=c.memory.slots, slot_dim=c.memory.dim,
        n_heads=c.memory.heads, topk=c.memory.topk,
        policy=c.memory.policy, use_decay_gate=c.memory.use_decay_gate,
        decay_rate=c.memory.decay_rate,
        bottleneck_dim=c.memory.bottleneck_dim,
        n_synthesis_layers=c.memory.n_synthesis_layers,
        synthesis_heads=c.memory.synthesis_heads,
        use_hebbian_graph=c.memory.use_hebbian_graph,
        hebbian_lr=c.memory.hebbian_lr, hebbian_decay=c.memory.hebbian_decay,
        graph_influence=c.memory.graph_influence, cfg=c,
    )


def test_reset_shapes_and_batch_isolation():
    bank = make_bank()
    stm, ltm = bank.reset_memory(3, torch.device("cpu"))
    assert stm.shape == (3, 8, 16)
    assert ltm.shape == (3, 12, 16)
    assert bank.stm_age.shape == (3, 8)
    assert bank.ltm_adjacency.shape == (3, 12, 12)


def test_read_write_shapes_and_finite_values():
    bank = make_bank()
    stm, _ = bank.reset_memory(2, torch.device("cpu"))
    keys = torch.randn(2, 2, 16)
    vals = torch.randn(2, 2, 16)
    erase = torch.sigmoid(torch.randn(2, 2))
    add = torch.sigmoid(torch.randn(2, 2))
    beta = torch.ones(2) * 2
    updated, weights, age = bank.write(
        stm, bank.stm_adjacency, bank.stm_age, bank.stm_prev_access_mean,
        keys, vals, erase, add, beta, bank.stm_decay_rate,
    )
    read, read_weights, confidence = bank.read(
        updated, bank.stm_adjacency, keys, beta, age
    )
    assert updated.shape == stm.shape
    assert weights.shape == (2, 2, 8)
    assert read.shape == (2, 16)
    assert read_weights.shape == (2, 2, 8)
    assert confidence.shape == (2,)
    assert torch.isfinite(updated).all()
    assert torch.allclose(read_weights.sum(-1), torch.ones(2, 2), atol=1e-5)


def test_meta_policy_is_deterministic():
    bank = make_bank().eval()
    mem, _ = bank.reset_memory(2, torch.device("cpu"))
    q = torch.randn(2, 2, 16)
    beta = torch.ones(2)
    a = bank.read(mem, bank.stm_adjacency, q, beta, bank.stm_age)
    b = bank.read(mem, bank.stm_adjacency, q, beta, bank.stm_age)
    assert torch.allclose(a[0], b[0])
    assert torch.allclose(a[1], b[1])


def test_decay_gate_starts_at_configured_rate():
    bank = make_bank()
    x = torch.ones(2, 8, 16)
    y = bank.apply_decay(x, 0.95)
    assert torch.allclose(y, x * 0.99, atol=1e-5)


def test_synthesizer_preserves_shape_and_finite_values():
    bank = make_bank()
    x = torch.randn(2, 8, 16)
    y = bank.synthesize(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
