import copy
import torch
from torch.utils.data import DataLoader

from config import cfg as global_cfg
from model.memnet import MemNet
from data.copy_dataset import CopyDataset


def test_memnet_forward_and_backward_smoke():
    c = copy.deepcopy(global_cfg)
    c.device = "cpu"
    c.train.use_compile = False
    c.train.mixed_precision = False
    c.model.vocab_size = 12
    c.model.embed_dim = 32
    c.model.hidden_dim = 64
    c.model.num_layers = 1
    c.model.num_heads_attn = 4
    c.model.max_seq_len = 32
    c.memory.dim = 16
    c.memory.heads = 2
    c.memory.topk = 2
    c.memory.stm_slots = 8
    c.memory.ltm_slots = 12
    c.memory.bottleneck_dim = 8
    c.memory.n_synthesis_layers = 1
    c.memory.synthesis_heads = 4
    c.memory.synthesis_interval = 2
    c.task.seq_len = 3
    c.task.delay_len = 2
    model = MemNet(c)
    x = torch.randint(0, c.model.vocab_size, (2, 7))
    result = model(x, return_attn=True)
    logits, recon, (r_stm, r_ltm), w, (a_stm, a_ltm) = result
    assert logits.shape == (2, 7, c.model.vocab_size)
    assert recon.shape[:2] == (2, 7)
    assert r_stm.shape[-1] == c.memory.stm_slots
    assert r_ltm.shape[-1] == c.memory.ltm_slots
    assert w.shape[-1] == c.memory.stm_slots
    loss = logits.square().mean() + recon.square().mean()
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
