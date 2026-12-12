import torch
from torch.utils.data import DataLoader

from config import BaseConfig
from data.counterfactual_branching import CounterfactualBranchingDataset
from model.memnet import MemNet
from model.rpsm import RPSMState
from train import run_epoch


def small_config():
    cfg = BaseConfig()
    cfg.device = "cpu"
    cfg.model.vocab_size = 12
    cfg.model.embed_dim = 16
    cfg.model.hidden_dim = 32
    cfg.model.num_layers = 1
    cfg.model.num_heads_attn = 4
    cfg.model.max_seq_len = 96
    cfg.memory.dim = 8
    cfg.memory.heads = 2
    cfg.memory.topk = 2
    cfg.memory.rpsm_basis_slots = 12
    cfg.memory.rpsm_residual_slots = 4
    cfg.task.num_pairs = 3
    cfg.task.num_queries = 2
    cfg.task.delay_len = 3
    cfg.train.lambda_closure = 0.1
    cfg.train.lambda_basis_rate = 0.005
    return cfg


def test_counterfactual_dataset_returns_shared_prefix_and_two_distinct_futures():
    cfg = small_config()
    dataset = CounterfactualBranchingDataset(cfg, "train")
    sample = dataset[7]
    assert len(sample) == 11
    (prefix, prefix_write, prefix_key,
     branch_a, target_a, write_a, key_a,
     branch_b, target_b, write_b, key_b) = sample

    assert prefix.ndim == branch_a.ndim == branch_b.ndim == 1
    assert branch_a.shape == branch_b.shape
    assert target_a.shape == branch_a.shape
    assert target_b.shape == branch_b.shape
    assert prefix_write.sum().item() == cfg.task.num_pairs
    assert prefix_key.sum().item() == cfg.task.num_pairs
    assert write_a.sum().item() == write_b.sum().item() == 1
    assert key_a.sum().item() == key_b.sum().item() == 1
    assert (target_a != -100).sum().item() == cfg.task.num_queries
    assert (target_b != -100).sum().item() == cfg.task.num_queries
    # Both futures update the same key to different values.
    assert torch.equal(branch_a[:2], branch_b[:2])
    assert branch_a[2].item() != branch_b[2].item()
    assert target_a[target_a != -100][0].item() == branch_a[2].item()
    assert target_b[target_b != -100][0].item() == branch_b[2].item()


def test_counterfactual_forward_forks_one_prefix_state_without_cross_branch_mutation():
    cfg = small_config()
    dataset = CounterfactualBranchingDataset(cfg, "train")
    batch = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
    (prefix, prefix_write, prefix_key,
     branch_a, target_a, write_a, key_a,
     branch_b, target_b, write_b, key_b) = batch
    model = MemNet(cfg)
    results = model.forward_counterfactual_branches(
        prefix, branch_a, branch_b,
        prefix_write, prefix_key,
        write_a, key_a, write_b, key_b,
        target_a, target_b,
        compute_closure=True,
    )
    assert results["logits_a"].shape == (2, branch_a.shape[1], cfg.model.vocab_size)
    assert results["logits_b"].shape == results["logits_a"].shape
    assert isinstance(results["shared_state"], RPSMState)
    shared_basis_before = results["shared_state"].basis_values.clone()
    assert torch.equal(results["shared_state"].basis_values, shared_basis_before)
    assert results["state_a"].steps == results["state_b"].steps
    assert results["shared_state"].steps == prefix.shape[1]
    assert torch.isfinite(results["auxiliary_a"]["closure_loss"])
    assert torch.isfinite(results["auxiliary_b"]["closure_loss"])
    assert not torch.equal(
        results["state_a"].basis_values, results["state_b"].basis_values
    )
    assert not torch.allclose(results["logits_a"], results["logits_b"])


def test_counterfactual_training_step_runs_with_both_branch_losses():
    cfg = small_config()
    dataset = CounterfactualBranchingDataset(cfg, "train")
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    model = MemNet(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    metrics = run_epoch(
        model,
        loader,
        optimizer,
        scaler,
        torch.device("cpu"),
        amp_enabled=False,
        max_steps=1,
        label="counterfactual branch smoke",
    )
    assert metrics["steps"] == 1
    assert metrics["tokens"] == 2 * 2 * cfg.task.num_queries
    assert metrics["loss"] > 0
    assert metrics["objective_loss"] >= metrics["loss"]
    assert metrics["closure_loss"] >= 0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert model.controller.embed.weight.grad is not None
    assert torch.isfinite(model.controller.embed.weight.grad).all()
