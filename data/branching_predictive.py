"""Synthetic branch/update recall task for evaluating recursive memory closure.

Each sequence writes a support table, applies one in-stream fact update, and then
queries both changed and unchanged keys.  The task tests whether a recurrent
memory updates its predictive state rather than averaging old and new values.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import TaskDataset


class BranchingPredictiveDataset(TaskDataset):
    """Support pairs -> update event -> delayed multi-query recall.

    Token protocol::

        (key_1, value_1, ... key_n, value_n, distractors..., UPDATE,
         changed_key, new_value, distractors..., QUERY, query_key_1, ...)

    Only key/value support and update payload positions are written.  Query
    positions are supervised with the *current* value after the update.
    """

    def __init__(self, cfg, split: str = "train") -> None:
        super().__init__(cfg.model.vocab_size)
        self.num_pairs = cfg.task.num_pairs
        self.num_queries = cfg.task.num_queries
        self.delay_len = cfg.task.delay_len
        self.split = split
        self.usable_tokens = self.vocab_size - 2
        if self.usable_tokens < 2:
            raise ValueError("branching task requires vocab_size >= 4")
        if not 1 <= self.num_pairs <= self.usable_tokens:
            raise ValueError("num_pairs must be in [1, vocab_size - 2]")
        if self.num_queries < 1 or self.delay_len < 0:
            raise ValueError("num_queries must be positive and delay_len non-negative")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        self.size = 10_000 if split == "train" else 2_000
        self.seed = int(cfg.seed) + (0 if split == "train" else 300_000)
        self.update_marker = self.vocab_size - 1

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + int(idx))
        keys = rng.choice(self.usable_tokens, size=self.num_pairs, replace=False).astype(np.int64)
        values = rng.integers(0, self.usable_tokens, size=self.num_pairs, dtype=np.int64)
        changed_index = int(rng.integers(0, self.num_pairs))
        old_value = int(values[changed_index])
        alternatives = np.delete(np.arange(self.usable_tokens), old_value)
        new_value = int(rng.choice(alternatives))
        current_values = values.copy()
        current_values[changed_index] = new_value

        query_indices = rng.integers(0, self.num_pairs, size=self.num_queries)
        # Ensure at least one query tests the updated fact.
        query_indices[0] = changed_index

        support_pairs = np.stack([keys, values], axis=1).reshape(-1)
        delay_a = np.zeros(self.delay_len, dtype=np.int64)
        update = np.asarray([self.update_marker, keys[changed_index], new_value], dtype=np.int64)
        delay_b = np.zeros(self.delay_len, dtype=np.int64)
        query = np.stack(
            [np.full(self.num_queries, self.query_marker, dtype=np.int64),
             keys[query_indices]], axis=1
        ).reshape(-1)
        input_seq = np.concatenate([support_pairs, delay_a, update, delay_b, query])

        target = np.full(input_seq.shape, -100, dtype=np.int64)
        query_key_start = len(support_pairs) + len(delay_a) + len(update) + len(delay_b) + 1
        query_positions = query_key_start + 2 * np.arange(self.num_queries)
        target[query_positions] = current_values[query_indices]

        write_mask = np.zeros_like(input_seq, dtype=np.bool_)
        write_mask[1 : 2 * self.num_pairs : 2] = True
        update_value_position = len(support_pairs) + len(delay_a) + 2
        write_mask[update_value_position] = True

        write_key_mask = np.zeros_like(input_seq, dtype=np.bool_)
        write_key_mask[: 2 * self.num_pairs : 2] = True
        update_key_position = len(support_pairs) + len(delay_a) + 1
        write_key_mask[update_key_position] = True

        return (
            torch.from_numpy(input_seq).long(),
            torch.from_numpy(target).long(),
            torch.from_numpy(write_mask),
            torch.from_numpy(write_key_mask),
        )
