import torch

from config import BaseConfig
from data.associative_recall import AssociativeRecallDataset
from model.memnet import MemNet
from torch.utils.data import DataLoader
from train import run_epoch


def small_config():
    config = BaseConfig()
    config.device = "cpu"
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
    config.task.num_pairs = 3
    config.task.delay_len = 4
    config.train.batch_size = 2
    return config


def test_memnet_forward_backward_and_auxiliary():
    config = small_config()
    model = MemNet(config)
    inputs = torch.randint(0, config.model.vocab_size - 2, (2, 12))
    write_mask = torch.ones_like(inputs, dtype=torch.bool)
    logits, reconstruction, auxiliary, state = model(
        inputs, return_attn=True, write_mask=write_mask, return_state=True
    )
    assert logits.shape == (2, 12, config.model.vocab_size)
    assert reconstruction.shape == (2, 12, config.model.embed_dim)
    assert auxiliary["read_weights_stm"].shape[:2] == (2, 12)
    assert auxiliary["retrieval_confidence"].shape == (2, 12)
    assert state.last_confidence.shape == (2,)
    assert state.steps == 12
    loss = logits.square().mean() + reconstruction.square().mean()
    loss.backward()
    assert model.controller.embed.weight.grad is not None
    assert torch.isfinite(model.controller.embed.weight.grad).all()


def test_streaming_state_continues_across_chunks():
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


def test_pair_binding_and_write_masks_are_supported():
    config = small_config()
    model = MemNet(config).eval()
    inputs = torch.tensor([[2, 3, 4], [2, 3, 4]])
    write_mask = torch.tensor([[False, True, False], [False, True, False]])
    key_mask = torch.tensor([[True, False, False], [True, False, False]])
    with torch.no_grad():
        _, _, _, state = model(
            inputs, write_mask=write_mask, write_key_mask=key_mask, return_state=True
        )
    assert state.stm.occupancy.sum(dim=-1).tolist() == [1.0, 1.0]
    assert not state.pending_key_valid.any()


def test_training_smoke_on_associative_data():
    config = small_config()
    dataset = AssociativeRecallDataset(config, "train")
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    model = MemNet(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    metrics = run_epoch(
        model, loader, optimizer, scaler, torch.device("cpu"),
        amp_enabled=False, max_steps=1, label="test train",
    )
    assert metrics["steps"] == 1
    assert metrics["tokens"] == 2 * config.task.num_queries
    assert metrics["loss"] > 0
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_controller_uses_shared_content_anchored_read_write_address():
    config = small_config()
    model = MemNet(config).eval()
    token = torch.tensor([[3]])
    previous_read = torch.zeros(1, config.memory.dim)
    previous_confidence = torch.zeros(1)
    with torch.no_grad():
        _, read_key, write_key, write_value, write_gate = model.controller(
            token, previous_read, previous_confidence, position_offset=0
        )
    assert torch.equal(read_key, write_key)
    assert read_key.shape == (1, config.memory.heads, config.memory.dim)
    assert write_value.shape == read_key.shape
    assert write_gate.shape == (1, config.memory.heads)
    assert torch.sigmoid(model.controller.context_key_gate).max().item() < 0.2
