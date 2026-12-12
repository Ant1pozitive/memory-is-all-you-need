import torch
import torch.nn.functional as F

from config import BaseConfig
from model.memnet import MemNet
from model.rpsm import RPSMState, RecursivePredictiveStateMemory


def make_memory(**overrides):
    settings = dict(
        dim=8,
        heads=2,
        event_dim=16,
        basis_slots=4,
        residual_slots=3,
        topk=2,
        match_threshold=0.90,
        value_match_threshold=0.55,
        surprise_threshold=100.0,
        age_penalty=2.0,
        counterexample_threshold=0.2,
    )
    settings.update(overrides)
    return RecursivePredictiveStateMemory(**settings)


def repeat_heads(value, heads=2):
    return value.unsqueeze(1).expand(-1, heads, -1).contiguous()


def test_empty_predictive_state_reads_zero_without_nan():
    memory = make_memory()
    state = memory.initial_state(2, torch.device("cpu"), torch.float32)
    query = torch.randn(2, 2, 8)
    read, confidence, updated, diagnostics = memory.read(state, query)
    assert torch.equal(read, torch.zeros_like(read))
    assert torch.equal(confidence, torch.zeros_like(confidence))
    assert torch.isfinite(read).all()
    assert torch.isfinite(diagnostics["read_weights"]).all()
    assert updated.basis_active.sum().item() == 0


def test_single_exact_association_is_retrieved_with_normalized_attention():
    memory = make_memory()
    state = memory.initial_state(1, torch.device("cpu"), torch.float32)
    key = F.normalize(torch.randn(1, 8), dim=-1)
    value = torch.randn(1, 8)
    state, write_diag = memory.write(state, repeat_heads(key), repeat_heads(value))
    read, confidence, state, read_diag = memory.read(state, repeat_heads(key))
    assert state.basis_active.sum().item() == 2
    assert torch.allclose(read, value, atol=1e-6, rtol=1e-6)
    assert confidence.item() > 0.8
    assert torch.allclose(
        read_diag["read_weights"].sum(dim=-1), torch.ones(1, 2), atol=1e-6
    )
    assert write_diag["expanded"].sum().item() == 2


def test_conflicting_value_allocates_a_new_version_and_prefers_recent_version():
    memory = make_memory(heads=1, topk=2)
    state = memory.initial_state(1, torch.device("cpu"), torch.float32)
    key = torch.tensor([[1.0, 0, 0, 0, 0, 0, 0, 0]])
    value_a = torch.tensor([[1.0, 0, 0, 0, 0, 0, 0, 0]])
    value_b = torch.tensor([[0.0, 1, 0, 0, 0, 0, 0, 0]])
    state, _ = memory.write(state, key.unsqueeze(1), value_a.unsqueeze(1))
    # Advance time to make the old version stale before recording the update.
    state = RPSMState(
        **{
            name: getattr(state, name)
            for name in state.__dataclass_fields__
            if name != "basis_age"
        },
        basis_age=state.basis_age + state.basis_active.float(),
    )
    state, write_diag = memory.write(state, key.unsqueeze(1), value_b.unsqueeze(1))
    read, _, _, read_diag = memory.read(state, key.unsqueeze(1), beta=12.0)
    assert state.basis_active.sum().item() == 2
    assert write_diag["expanded"].item() == 1.0
    assert read_diag["read_weights"].max().item() > 0.75
    assert F.cosine_similarity(read, value_b).item() > F.cosine_similarity(read, value_a).item()


def test_counterfactual_branches_diverge_without_mutating_shared_prefix():
    memory = make_memory(heads=1, topk=2)
    state = memory.initial_state(1, torch.device("cpu"), torch.float32)
    key = torch.tensor([[1.0, 0, 0, 0, 0, 0, 0, 0]])
    value = torch.tensor([[0.0, 0, 1, 0, 0, 0, 0, 0]])
    state, _ = memory.write(state, key.unsqueeze(1), value.unsqueeze(1))
    shared = state.clone()
    branch_a = shared.clone()
    branch_b = shared.clone()
    value_a = torch.tensor([[1.0, 0, 0, 0, 0, 0, 0, 0]])
    value_b = torch.tensor([[0.0, 1, 0, 0, 0, 0, 0, 0]])
    branch_a, _ = memory.write(
        branch_a, key.unsqueeze(1), value_a.unsqueeze(1), force_expand=torch.tensor([True])
    )
    branch_b, _ = memory.write(
        branch_b, key.unsqueeze(1), value_b.unsqueeze(1), force_expand=torch.tensor([True])
    )
    read_a, _, _, _ = memory.read(branch_a, key.unsqueeze(1), beta=12.0)
    read_b, _, _, _ = memory.read(branch_b, key.unsqueeze(1), beta=12.0)
    assert torch.allclose(shared.basis_values, state.basis_values)
    assert not torch.allclose(read_a, read_b)


def test_counterexample_expansion_is_masked_and_increments_counter():
    memory = make_memory(heads=2)
    state = memory.initial_state(2, torch.device("cpu"), torch.float32)
    keys = torch.randn(2, 2, 8)
    corrections = torch.randn(2, 2, 8)
    mask = torch.tensor([True, False])
    updated, diagnostics = memory.expand_from_counterexample(state, keys, corrections, mask)
    assert updated.basis_active.sum(dim=(-1, -2)).tolist() == [2, 0]
    assert updated.counterexamples.tolist() == [1, 0]
    assert diagnostics["expanded"].sum(dim=-1).tolist() == [2.0, 0.0]


def test_basis_and_residual_channels_are_strictly_bounded():
    memory = make_memory(heads=2, basis_slots=3, residual_slots=2, topk=2)
    state = memory.initial_state(1, torch.device("cpu"), torch.float32)
    for index in range(12):
        key = torch.zeros(1, 2, 8)
        key[..., index % 8] = 1.0
        value = torch.zeros(1, 2, 8)
        value[..., (index + 1) % 8] = 1.0
        state, _ = memory.write(state, key, value, force_expand=torch.tensor([True]))
    assert state.basis_active.shape[-1] == 3
    assert state.basis_active.sum().item() <= 2 * 3
    assert state.residual_active.shape[-1] == 2
    assert state.residual_active.sum().item() <= 2
    assert state.residual_active.any()


def test_masked_write_is_exact_noop_for_predictive_basis():
    memory = make_memory()
    state = memory.initial_state(2, torch.device("cpu"), torch.float32)
    updated, diagnostics = memory.write(
        state,
        torch.randn(2, 2, 8),
        torch.randn(2, 2, 8),
        write_mask=torch.zeros(2, dtype=torch.bool),
    )
    assert torch.equal(updated.basis_keys, state.basis_keys)
    assert torch.equal(updated.basis_values, state.basis_values)
    assert torch.equal(updated.basis_active, state.basis_active)
    assert diagnostics["expanded"].count_nonzero().item() == 0


def test_gradients_flow_through_recursive_updates_and_retrieval():
    memory = make_memory()
    state = memory.initial_state(2, torch.device("cpu"), torch.float32)
    keys = torch.randn(2, 2, 8, requires_grad=True)
    values = torch.randn(2, 2, 8, requires_grad=True)
    state, _ = memory.write(state, keys, values)
    event = torch.randn(2, 16, requires_grad=True)
    state, update_diag = memory.advance(state, event)
    query = keys + 0.01 * torch.randn_like(keys)
    read, confidence, _, _ = memory.read(state, query)
    loss = read.square().mean() + confidence.mean() + update_diag["surprise"].mean()
    loss.backward()
    for tensor in (keys.grad, values.grad, event.grad, memory.event_projection.weight.grad):
        assert tensor is not None
        assert torch.isfinite(tensor).all()


def test_rpsm_state_clone_and_detach_have_expected_graph_semantics():
    memory = make_memory()
    state = memory.initial_state(1, torch.device("cpu"), torch.float32)
    keys = torch.randn(1, 2, 8, requires_grad=True)
    values = torch.randn(1, 2, 8, requires_grad=True)
    state, _ = memory.write(state, keys, values)
    clone = state.clone()
    detached = state.detach()
    assert clone.basis_values.requires_grad
    assert not detached.basis_values.requires_grad
    assert torch.equal(clone.basis_values, state.basis_values)
    assert torch.equal(detached.basis_values, state.basis_values)


def test_full_sequence_and_streamed_chunks_have_same_predictions():
    cfg = BaseConfig()
    cfg.model.vocab_size = 12
    cfg.model.embed_dim = 16
    cfg.model.hidden_dim = 32
    cfg.model.num_layers = 1
    cfg.model.num_heads_attn = 4
    cfg.model.max_seq_len = 64
    cfg.memory.dim = 8
    cfg.memory.heads = 2
    cfg.memory.topk = 2
    cfg.memory.rpsm_basis_slots = 8
    cfg.memory.rpsm_residual_slots = 3
    model = MemNet(cfg).eval()
    tokens = torch.randint(0, 10, (2, 12))
    with torch.no_grad():
        full_logits, _, _, full_state = model(tokens, return_state=True)
        first_logits, _, _, stream_state = model(tokens[:, :5], return_state=True)
        second_logits, _, _, stream_state = model(
            tokens[:, 5:], memory_state=stream_state, return_state=True
        )
    streamed_logits = torch.cat([first_logits, second_logits], dim=1)
    assert torch.allclose(full_logits, streamed_logits, atol=1e-6, rtol=1e-6)
    assert torch.allclose(full_state.core, stream_state.core, atol=1e-6, rtol=1e-6)
    assert torch.equal(full_state.basis_active, stream_state.basis_active)


def test_streamed_closure_teacher_requires_and_accepts_exact_prefix():
    cfg = BaseConfig()
    cfg.model.vocab_size = 12
    cfg.model.embed_dim = 16
    cfg.model.hidden_dim = 32
    cfg.model.num_layers = 1
    cfg.model.num_heads_attn = 4
    cfg.model.max_seq_len = 64
    cfg.memory.dim = 8
    cfg.memory.heads = 2
    cfg.memory.topk = 2
    cfg.memory.rpsm_basis_slots = 8
    cfg.memory.rpsm_residual_slots = 3
    cfg.memory.rpsm_counterexample_threshold = 0.0
    model = MemNet(cfg).eval()
    prefix = torch.tensor([[1, 2, 3, 4]])
    continuation = torch.tensor([[5, 6, 7]])
    with torch.no_grad():
        _, _, _, state = model(prefix, return_state=True)
        logits, _, auxiliary, new_state = model(
            continuation,
            memory_state=state,
            teacher_prefix=prefix,
            compute_closure=True,
            closure_mask=torch.ones_like(continuation, dtype=torch.bool),
            return_attn=True,
            return_state=True,
        )
    assert logits.shape == (1, 3, cfg.model.vocab_size)
    assert torch.isfinite(auxiliary["closure_loss"])
    assert new_state.steps == 7
