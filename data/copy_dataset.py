import numpy as np
import torch
from torch.utils.data import Dataset


class CopyDataset(Dataset):
    """Delayed copy task. Only the initial payload is eligible for memory writes."""

    def __init__(self, cfg, split: str = "train"):
        self.cfg = cfg
        self.vocab_size = cfg.model.vocab_size
        self.seq_len = cfg.task.seq_len
        self.delay_len = cfg.task.delay_len
        if self.seq_len < 1 or self.delay_len < 0:
            raise ValueError("seq_len must be positive and delay_len non-negative")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        self.size = 10000 if split == "train" else 1000
        self.split = split
        self.seed = cfg.seed + (0 if split == "train" else 100_000)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed + int(idx))
        payload = rng.integers(0, self.vocab_size - 1, size=self.seq_len, dtype=np.int64)
        delay = np.zeros(self.delay_len, dtype=np.int64)
        output_query = np.zeros(self.seq_len, dtype=np.int64)
        input_seq = np.concatenate(
            [payload, delay, np.array([self.vocab_size - 1], dtype=np.int64), output_query]
        )
        target = np.concatenate(
            [np.full(self.seq_len + self.delay_len + 1, -100, dtype=np.int64), payload]
        )
        write_mask = np.zeros_like(input_seq, dtype=np.bool_)
        write_mask[: self.seq_len] = True
        write_key_mask = np.zeros_like(input_seq, dtype=np.bool_)
        return (
            torch.from_numpy(input_seq).long(),
            torch.from_numpy(target).long(),
            torch.from_numpy(write_mask),
            torch.from_numpy(write_key_mask),
        )
