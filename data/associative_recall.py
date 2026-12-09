import numpy as np
import torch

from .base import TaskDataset


class AssociativeRecallDataset(TaskDataset):
    """Multi-query key/value recall after a configurable distractor delay.

    Format: ``(key_1, value_1, ..., key_n, value_n, delay...,
    QUERY, query_key_1, ..., QUERY, query_key_q)``.

    Each query-key position is supervised with its corresponding value. Only
    the support key/value prefix is written; delay and query tokens cannot
    pollute the memory. This is a compact synthetic MQAR-style task, not the
    canonical published MQAR implementation.
    """

    def __init__(self, cfg, split: str = "train"):
        super().__init__(cfg.model.vocab_size)
        self.num_pairs = cfg.task.num_pairs
        self.num_queries = getattr(cfg.task, "num_queries", 1)
        self.delay_len = cfg.task.delay_len
        if self.num_pairs < 1 or self.num_pairs > self.vocab_size - 2:
            raise ValueError("num_pairs must be in [1, vocab_size - 2]")
        if self.num_queries < 1 or self.delay_len < 0:
            raise ValueError("num_queries must be positive and delay_len non-negative")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        self.size = 10000 if split == "train" else 1000
        self.seed = cfg.seed + (0 if split == "train" else 200_000)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed + int(idx))
        usable_tokens = self.vocab_size - 2
        keys = rng.choice(usable_tokens, size=self.num_pairs, replace=False).astype(np.int64)
        values = rng.integers(0, usable_tokens, size=self.num_pairs, dtype=np.int64)
        query_indices = rng.integers(0, self.num_pairs, size=self.num_queries)
        pairs = np.stack([keys, values], axis=1).reshape(-1)
        delay = np.zeros(self.delay_len, dtype=np.int64)
        query_events = np.stack(
            [np.full(self.num_queries, self.query_marker, dtype=np.int64),
             keys[query_indices]],
            axis=1,
        ).reshape(-1)
        input_seq = np.concatenate([pairs, delay, query_events])

        target = np.full(input_seq.shape, -100, dtype=np.int64)
        query_key_positions = 2 * self.num_pairs + self.delay_len + 1 + 2 * np.arange(self.num_queries)
        target[query_key_positions] = values[query_indices]

        write_mask = np.zeros_like(input_seq, dtype=np.bool_)
        write_mask[1 : 2 * self.num_pairs : 2] = True  # payload positions commit bindings
        write_key_mask = np.zeros_like(input_seq, dtype=np.bool_)
        write_key_mask[: 2 * self.num_pairs : 2] = True  # key positions are buffered
        return (
            torch.from_numpy(input_seq).long(),
            torch.from_numpy(target).long(),
            torch.from_numpy(write_mask),
            torch.from_numpy(write_key_mask),
        )
