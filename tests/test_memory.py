import torch

from config import BaseConfig
from model.associative_memory import AssociativeMemoryBank, MOSAICMemory


def make_bank(slots=8, dim=8, heads=2):
    return AssociativeMemoryBank(
        slots=slots,
        dim=dim,
        heads=heads,
        topk=min(4, slots),
        match_threshold=0.85,
        value_match_threshold=0.25,
    )


def repeated(x, heads=2):
    return x.unsqueeze(1).expand(-1, heads, -1).contiguous()


def test_empty_read_is_finite_and_zero():
    bank = make_bank()
    state = bank.initial_state(2, torch.device("cpu"), torch.float32)
    query = torch.randn(2, 2, 8)
    read, weights, confidence, _ = bank.read(state, query, torch.ones(2))
    assert torch.isfinite(read).all()
    assert torch.isfinite(weights).all()
    assert torch.equal(read, torch.zeros_like(read))
    assert torch.equal(confidence, torch.zeros_like(confidence))
    assert weights.sum().item() == 0.0


def test_write_read_exact_address():
    bank = make_bank()
    state = bank.initial_state(1, torch.device("cpu"), torch.float32)
    key = torch.nn.functional.normalize(torch.randn(1, 8), dim=-1)
    value = torch.randn(1, 8)
    state, write_weights = bank.write(state, repeated(key), repeated(value), torch.ones(1))
    read, weights, confidence, _ = bank.read(state, repeated(key), torch.ones(2) * 10)
    assert state.occupancy.sum().item() == 1
    assert write_weights.sum().item() == 1
    assert weights.sum().item() == 2
    assert read.shape == value.shape
    assert torch.isfinite(read).all()
    assert confidence.item() > 0
    stored_index = state.occupancy.argmax(dim=-1)
    assert weights[0, 0, stored_index].item() > 0.99


def test_conflicting_value_splits_slot_and_marks_ambiguity():
    bank = make_bank()
    state = bank.initial_state(1, torch.device("cpu"), torch.float32)
    key = torch.nn.functional.normalize(torch.randn(1, 8), dim=-1)
    value_a = torch.tensor([[1.0, 0, 0, 0, 0, 0, 0, 0]])
    value_b = torch.tensor([[0.0, 1, 0, 0, 0, 0, 0, 0]])
    state, _ = bank.write(state, repeated(key), repeated(value_a), torch.ones(1))
    state, _ = bank.write(state, repeated(key), repeated(value_b), torch.ones(1))
    assert state.occupancy.sum().item() == 2
    assert state.ambiguity.sum().item() > 0


def test_compatible_rewrite_updates_precision_without_allocating():
    bank = make_bank()
    state = bank.initial_state(1, torch.device("cpu"), torch.float32)
    key = torch.nn.functional.normalize(torch.randn(1, 8), dim=-1)
    value = torch.randn(1, 8)
    state, _ = bank.write(state, repeated(key), repeated(value), torch.ones(1))
    before = state.key_precision.sum().item()
    state, _ = bank.write(state, repeated(key), repeated(value), torch.ones(1))
    assert state.occupancy.sum().item() == 1
    assert state.key_precision.sum().item() > before


def test_write_mask_isolated_per_batch_item():
    bank = make_bank()
    state = bank.initial_state(2, torch.device("cpu"), torch.float32)
    keys = repeated(torch.randn(2, 8))
    values = repeated(torch.randn(2, 8))
    state, _ = bank.write(
        state, keys, values, torch.ones(2), write_mask=torch.tensor([True, False])
    )
    assert state.occupancy[0].sum().item() == 1
    assert state.occupancy[1].sum().item() == 0


def test_read_weights_are_sparse_and_normalized():
    bank = make_bank()
    state = bank.initial_state(1, torch.device("cpu"), torch.float32)
    for _ in range(5):
        state, _ = bank.write(
            state,
            repeated(torch.randn(1, 8)),
            repeated(torch.randn(1, 8)),
            torch.ones(1),
        )
    _, weights, _, _ = bank.read(state, torch.randn(1, 2, 8), torch.ones(2))
    assert torch.allclose(weights.sum(-1), torch.ones(1, 2), atol=1e-6)
    assert (weights > 0).sum(-1).max().item() <= bank.topk


def test_dual_store_consolidation_moves_only_used_memories():
    cfg = BaseConfig()
    cfg.memory.dim = 8
    cfg.memory.heads = 2
    cfg.memory.topk = 2
    cfg.memory.stm_slots = 4
    cfg.memory.ltm_slots = 8
    cfg.memory.consolidation_topk = 2
    cfg.memory.consolidation_min_importance = 0.001
    memory = MOSAICMemory(cfg)
    state = memory.initial_state(1, torch.device("cpu"), torch.float32)
    keys = repeated(torch.nn.functional.normalize(torch.randn(1, 8), dim=-1))
    values = repeated(torch.randn(1, 8))
    state, _ = memory.write(state, keys, values, torch.ones(1))
    state.stm.importance[0, 0] = 0.5
    state = memory.consolidate(state)
    assert state.stm.occupancy.sum().item() == 0
    assert state.ltm.occupancy.sum().item() == 1


def test_bank_operations_are_deterministic():
    bank = make_bank()
    state = bank.initial_state(1, torch.device("cpu"), torch.float32)
    key = repeated(torch.randn(1, 8))
    value = repeated(torch.randn(1, 8))
    state, _ = bank.write(state, key, value, torch.ones(1))
    first = bank.read(state, key, torch.ones(2))
    second = bank.read(state, key, torch.ones(2))
    assert torch.equal(first[1], second[1])
    assert torch.equal(first[2], second[2])


def test_multivalued_address_reuses_matching_payload_variant():
    bank = make_bank()
    state = bank.initial_state(1, torch.device("cpu"), torch.float32)
    key = torch.nn.functional.normalize(torch.randn(1, 8), dim=-1)
    value_a = torch.tensor([[1.0, 0, 0, 0, 0, 0, 0, 0]])
    value_b = torch.tensor([[0.0, 1, 0, 0, 0, 0, 0, 0]])
    state, _ = bank.write(state, repeated(key), repeated(value_a), torch.ones(1))
    state, _ = bank.write(state, repeated(key), repeated(value_b), torch.ones(1))
    precision_before = state.value_precision.sum().item()

    state, write_weights = bank.write(
        state, repeated(key), repeated(value_b), torch.ones(1)
    )

    assert state.occupancy.sum().item() == 2
    assert write_weights.sum().item() == 1
    assert state.value_precision.sum().item() > precision_before


def test_unrelated_low_precision_slot_does_not_reduce_query_confidence():
    bank = make_bank()
    state = bank.initial_state(1, torch.device("cpu"), torch.float32)
    query_key = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0, 0, 0, 0, 0, 0, 0]]), dim=-1
    )
    value = torch.tensor([[0.0, 1, 0, 0, 0, 0, 0, 0]])
    state, _ = bank.write(
        state, repeated(query_key), repeated(value), torch.ones(1)
    )
    _, _, confidence_before, _ = bank.read(
        state, repeated(query_key), torch.ones(2) * 12
    )

    unrelated_key = torch.nn.functional.normalize(
        torch.tensor([[0.0, 0, 1, 0, 0, 0, 0, 0]]), dim=-1
    )
    unrelated_value = torch.tensor([[0.0, 0, 0, 1, 0, 0, 0, 0]])
    state, _ = bank.write(
        state, repeated(unrelated_key), repeated(unrelated_value), torch.ones(1)
    )
    # Model an uncertain unrelated trace; the selected exact match remains intact.
    state.key_precision[0, 1].fill_(0.01)
    state.value_precision[0, 1].fill_(0.01)
    _, _, confidence_after, _ = bank.read(
        state, repeated(query_key), torch.ones(2) * 12
    )

    assert torch.allclose(confidence_before, confidence_after, atol=2e-2, rtol=2e-2)


def test_global_margin_detects_ambiguity_even_when_topk_is_one():
    bank = AssociativeMemoryBank(
        slots=4, dim=8, heads=2, topk=1, match_threshold=0.85,
        value_match_threshold=0.25,
    )
    state = bank.initial_state(1, torch.device("cpu"), torch.float32)
    key = torch.nn.functional.normalize(torch.randn(1, 8), dim=-1)
    value_a = torch.tensor([[1.0, 0, 0, 0, 0, 0, 0, 0]])
    value_b = torch.tensor([[0.0, 1, 0, 0, 0, 0, 0, 0]])
    state, _ = bank.write(state, repeated(key), repeated(value_a), torch.ones(1))
    _, _, clean_confidence, _ = bank.read(state, repeated(key), torch.ones(2) * 12)
    state, _ = bank.write(state, repeated(key), repeated(value_b), torch.ones(1))
    _, _, ambiguous_confidence, _ = bank.read(
        state, repeated(key), torch.ones(2) * 12
    )

    assert ambiguous_confidence.item() < clean_confidence.item()
    assert ambiguous_confidence.item() < 0.25


def test_write_does_not_double_advance_slot_age():
    bank = make_bank()
    state = bank.initial_state(1, torch.device("cpu"), torch.float32)
    key_a = torch.tensor([[1.0, 0, 0, 0, 0, 0, 0, 0]])
    key_b = torch.tensor([[0.0, 1, 0, 0, 0, 0, 0, 0]])
    value = torch.randn(1, 8)
    state, _ = bank.write(state, repeated(key_a), repeated(value), torch.ones(1))
    state, _ = bank.write(state, repeated(key_b), repeated(value), torch.ones(1))
    # Retrieve slot B; slot A ages once. A masked writer call in the same
    # model timestep must not count as another elapsed step for slot A.
    _, _, _, state = bank.read(state, repeated(key_b), torch.ones(2) * 12)
    age_after_read = state.age[0, 0].item()
    state, _ = bank.write(
        state, repeated(key_b), repeated(torch.randn(1, 8)), torch.ones(1),
        write_mask=torch.tensor([False]),
    )
    assert age_after_read == 1.0
    assert state.age[0, 0].item() == age_after_read


def test_memory_normalizes_mixed_precision_inputs_to_state_dtype():
    bank = make_bank()
    state = bank.initial_state(1, torch.device("cpu"), torch.float32)
    key = torch.nn.functional.normalize(torch.randn(1, 8), dim=-1)
    value = torch.randn(1, 8)
    state, _ = bank.write(
        state,
        repeated(key).to(torch.bfloat16),
        repeated(value).to(torch.bfloat16),
        torch.ones(1).to(torch.bfloat16),
    )
    read, weights, confidence, _ = bank.read(
        state, repeated(key).to(torch.bfloat16), torch.ones(2).to(torch.bfloat16) * 10
    )
    assert read.dtype == torch.float32
    assert weights.dtype == torch.float32
    assert torch.isfinite(confidence).all()
