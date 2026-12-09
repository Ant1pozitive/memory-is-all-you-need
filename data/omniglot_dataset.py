"""Synthetic few-shot label-association task (not the Omniglot image benchmark)."""

import numpy as np
import torch

from .base import TaskDataset


class OmniglotDataset(TaskDataset):
    """Toy N-way K-shot classification expressed as token associations.

    A support set binds a unique visual-proxy token to a class token; after a
    delay, a query proxy must retrieve its class. This is intentionally a
    symbolic proxy and does not load real Omniglot images.
    """

    def __init__(self, cfg, split: str = "train"):
        super().__init__(cfg.model.vocab_size)
        self.num_classes = cfg.task.num_classes
        self.shots = 5
        self.delay_len = cfg.task.delay_len
        if self.num_classes < 2 or self.num_classes > self.vocab_size - 2:
            raise ValueError("num_classes must be in [2, vocab_size - 2]")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        self.size = 5000 if split == "train" else 500
        self.seed = cfg.seed + (0 if split == "train" else 300_000)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed + int(idx))
        key_pool = np.arange(self.vocab_size - 2, dtype=np.int64)
        keys = rng.choice(key_pool, size=self.num_classes, replace=False)
        classes = np.arange(self.num_classes, dtype=np.int64)
        support_keys = np.repeat(keys, self.shots)
        support_values = np.repeat(classes, self.shots)
        order = rng.permutation(support_keys.shape[0])
        pairs = np.stack([support_keys[order], support_values[order]], axis=1).reshape(-1)
        query_class = int(rng.integers(0, self.num_classes))
        query_key = keys[query_class]
        input_seq = np.concatenate(
            [pairs, np.zeros(self.delay_len, dtype=np.int64),
             np.array([self.query_marker, query_key], dtype=np.int64)]
        )
        target = np.full(input_seq.shape, -100, dtype=np.int64)
        target[-1] = query_class
        write_mask = np.zeros_like(input_seq, dtype=np.bool_)
        write_mask[1 : pairs.shape[0] : 2] = True
        write_key_mask = np.zeros_like(input_seq, dtype=np.bool_)
        write_key_mask[: pairs.shape[0] : 2] = True
        return (
            torch.from_numpy(input_seq).long(),
            torch.from_numpy(target).long(),
            torch.from_numpy(write_mask),
            torch.from_numpy(write_key_mask),
        )
