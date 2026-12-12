import torch
from torch.utils.data import DataLoader

from config import BaseConfig
from data.associative_recall import AssociativeRecallDataset
from data.branching_predictive import BranchingPredictiveDataset
from data.counterfactual_branching import CounterfactualBranchingDataset
from model.memnet import MemNet
from model.rpsm import RPSMState
from train import get_dataset, run_epoch


def small_config(architecture="rpsm"):
    config = BaseConfig()
    config.device = "cpu"
    config.memory.architecture = architecture
    config.model.vocab_size = 12
    config.model.embed_dim = 16
    config.model.hidden_dim = 32
    config.model.num_layers = 1
    config.model.num_heads_attn = 4
    config.model.max_seq_len = 128
    config.memory.dim = 8
    config.memory.heads = 2
    config.memory.topk = 2
    config.memory.stm_slots = 8
    config.memory.ltm_slots = 16
    config.memory.consolidation_interval = 8
    config.memory.consolidation_topk = 2
    config.memory.feature_dim = 12
    config.memory.rpsm_basis_slots = 8
    config.memory.rpsm_residual_slots = 3
    config.task.num_pairs = 3
    config.task.num_queries = 2
    config.task.delay_len = 4
    config.train.batch_size = 2
    return config


def test_default_rpsm_forward_backward_and_auxiliary():
    config = small_config()
    model = MemNet(config)
    inputs = torch.randint(0, config.model.vocab_size - 2, (2, 12))
    write_mask = torch.ones_like(inputs, dtype=torch.bool)
    logits, reconstruction, auxiliary, state = model(
        inputs,
        return_attn=True,
        write_mask=write_mask,
        compute_closure=True,
        closure_mask=torch.ones_like(write_mask),
        return_state=True,
    )
    assert isinstance(state, RPSMState)
    assert logits.shape == (2, 12, config.model.vocab_size)
    assert reconstruction.shape == (2, 12, config.model.embed_dim)
    assert auxiliary["read_weights"].shape[:2] == (2, 12)
    assert auxiliary["closure_kl_per_token"].shape == (2, 12)
    assert torch.isfinite(auxiliary["closure_loss"])
    loss = logits.square().mean() + auxiliary["closure_loss"]
    loss.backward()
    assert model.controller.embed.weight.grad is not None
    assert torch.isfinite(model.controller.embed.weight.grad).all()
    assert model.counterexample_projection.weight.grad is not None
    assert torch.isfinite(model.counterexample_projection.weight.grad).all()
    assert state.steps == 12


def test_rpsm_streaming_state_continues_across_chunks():
    config = small_config()
    model = MemNet(config).eval()
    first = torch.randint(0, config.model.vocab_size - 2, (2, 5))
    second = torch.randint(0, config.model.vocab_size - 2, (2, 5))
    with torch.no_grad():
        _, _, _, state = model(first, return_state=True)
        _, _, _, state = model(second, memory_state=state, return_state=True)
    assert state.steps == 10
    assert state.last_read.shape == (2, config.memory.dim)
    assert state.last_confidence.shape == (2,)
    assert state.core.shape == (2, config.memory.dim)


def test_rpsm_pair_binding_and_write_masks_are_supported():
    config = small_config()
    model = MemNet(config).eval()
    inputs = torch.tensor([[2, 3, 4], [2, 3, 4]])
    write_mask = torch.tensor([[False, True, False], [False, True, False]])
    key_mask = torch.tensor([[True, False, False], [True, False, False]])
    with torch.no_grad():
        _, _, _, state = model(
            inputs, write_mask=write_mask, write_key_mask=key_mask, return_state=True
        )
    assert state.basis_active.sum(dim=(-1, -2)).tolist() == [2, 2]
    assert not state.pending_key_valid.any()


def test_rpsm_training_smoke_on_associative_data():
    config = small_config()
    dataset = AssociativeRecallDataset(config, "train")
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    model = MemNet(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    metrics = run_epoch(
        model, loader, optimizer, scaler, torch.device("cpu"),
        amp_enabled=False, max_steps=1, label="test rpsm train",
    )
    assert metrics["steps"] == 1
    assert metrics["tokens"] == 2 * config.task.num_queries
    assert metrics["loss"] > 0
    assert metrics["objective_loss"] >= metrics["loss"]
    assert metrics["closure_loss"] >= 0
    assert metrics["basis_rate"] >= 0
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_branching_dataset_has_changed_and_unchanged_queries():
    config = small_config()
    dataset = BranchingPredictiveDataset(config, "val")
    inputs, targets, write_mask, write_key_mask = dataset[0]
    assert inputs.ndim == 1
    assert targets.shape == inputs.shape
    assert write_mask.shape == inputs.shape
    assert write_key_mask.shape == inputs.shape
    assert (targets != -100).sum().item() == config.task.num_queries
    assert write_mask.sum().item() == config.task.num_pairs + 1
    assert write_key_mask.sum().item() == config.task.num_pairs + 1


def test_mosaic_and_ppm_remain_selectable_baselines():
    for architecture in ("mosaic", "predictive_bayes"):
        config = small_config(architecture)
        model = MemNet(config).eval()
        tokens = torch.randint(0, config.model.vocab_size - 2, (1, 5))
        with torch.no_grad():
            logits, _, _, state = model(tokens, return_state=True)
        assert logits.shape == (1, 5, config.model.vocab_size)
        assert state.steps == 5


def test_causal_teacher_is_invariant_to_future_tokens():
    config = small_config()
    model = MemNet(config).eval()
    prefix_a = torch.tensor([[1, 2, 3, 4]])
    prefix_b = torch.tensor([[1, 2, 3, 7]])
    with torch.no_grad():
        logits_a = model.controller.full_context_logits(prefix_a)
        logits_b = model.controller.full_context_logits(prefix_b)
    # Positions strictly before the changed future token must be identical.
    assert torch.allclose(logits_a[:, :3], logits_b[:, :3], atol=1e-6, rtol=1e-6)


def test_counterfactual_dataset_is_selectable_through_training_factory():
    config = small_config()
    dataset = CounterfactualBranchingDataset(config, "val")
    assert len(dataset[0]) == 11
    from_factory = get_dataset("counterfactual", config, "val")
    assert isinstance(from_factory, CounterfactualBranchingDataset)
