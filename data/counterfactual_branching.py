"""Paired counterfactual-branch task for recursive predictive-state memory.

A single support prefix is shared by two futures. Each branch changes the same
key to a different value and then receives the same query keys. The model must
fork its memory state, update each branch independently, and preserve the
branch-specific answers.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import TaskDataset


class CounterfactualBranchingDataset(TaskDataset):
    """Return a shared prefix and two mutually exclusive update continuations.

    Return order:
        prefix, prefix_write_mask, prefix_key_mask,
        branch_a, target_a, write_a, key_a,
        branch_b, target_b, write_b, key_b

    The branch inputs are aligned in length and query the same keys. Their first
    query is always the updated key, making the counterfactual distinction
    directly measurable. Remaining queries cover unchanged associations.
    """

    def __init__(self, cfg, split: str = "train") -> None:
        super().__init__(cfg.model.vocab_size)
        self.num_pairs = int(cfg.task.num_pairs)
        self.num_queries = int(cfg.task.num_queries)
        self.delay_len = int(cfg.task.delay_len)
        self.split = split
        self.usable_tokens = self.vocab_size - 2
        if self.usable_tokens < 3:
            raise ValueError("counterfactual branching requires vocab_size >= 5")
        if not 1 <= self.num_pairs <= self.usable_tokens:
            raise ValueError("num_pairs must be in [1, vocab_size - 2]")
        if self.num_queries < 1 or self.delay_len < 0:
            raise ValueError("num_queries must be positive and delay_len non-negative")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        self.size = 10_000 if split == "train" else 2_000
        self.seed = int(cfg.seed) + (0 if split == "train" else 300_000)
        self.update_marker = self.delim

    def __len__(self) -> int:
        return self.size

    def _build_branch(
        self,
        changed_key: int,
        new_value: int,
        query_keys: np.ndarray,
        current_values: np.ndarray,
    ):
        query_tokens = np.stack(
            [np.full(self.num_queries, self.query_marker, dtype=np.int64), query_keys],
            axis=1,
        ).reshape(-1)
        delay = np.zeros(self.delay_len, dtype=np.int64)
        update = np.asarray(
            [self.update_marker, changed_key, new_value], dtype=np.int64
        )
        branch = np.concatenate([update, delay, query_tokens])

        targets = np.full(branch.shape, -100, dtype=np.int64)
        query_key_start = len(update) + len(delay) + 1
        query_positions = query_key_start + 2 * np.arange(self.num_queries)
        targets[query_positions] = current_values

        write_mask = np.zeros_like(branch, dtype=np.bool_)
        write_mask[2] = True  # Commit new value under the pending changed key.
        write_key_mask = np.zeros_like(branch, dtype=np.bool_)
        write_key_mask[1] = True
        return (
            torch.from_numpy(branch).long(),
            torch.from_numpy(targets).long(),
            torch.from_numpy(write_mask),
            torch.from_numpy(write_key_mask),
        )

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + int(idx))
        keys = rng.choice(
            self.usable_tokens, size=self.num_pairs, replace=False
        ).astype(np.int64)
        values = rng.integers(
            0, self.usable_tokens, size=self.num_pairs, dtype=np.int64
        )
        changed_index = int(rng.integers(0, self.num_pairs))
        old_value = int(values[changed_index])
        alternatives = np.delete(np.arange(self.usable_tokens), old_value)
        new_values = rng.choice(alternatives, size=2, replace=False).astype(np.int64)

        query_indices = rng.integers(0, self.num_pairs, size=self.num_queries)
        query_indices[0] = changed_index
        query_keys = keys[query_indices]

        current_a = values.copy()
        current_b = values.copy()
        current_a[changed_index] = int(new_values[0])
        current_b[changed_index] = int(new_values[1])

        prefix = np.stack([keys, values], axis=1).reshape(-1)
        prefix_write_mask = np.zeros_like(prefix, dtype=np.bool_)
        prefix_write_mask[1::2] = True
        prefix_key_mask = np.zeros_like(prefix, dtype=np.bool_)
        prefix_key_mask[::2] = True

        branch_a = self._build_branch(
            int(keys[changed_index]), int(new_values[0]), query_keys, current_a[query_indices]
        )
        branch_b = self._build_branch(
            int(keys[changed_index]), int(new_values[1]), query_keys, current_b[query_indices]
        )
        return (
            torch.from_numpy(prefix).long(),
            torch.from_numpy(prefix_write_mask),
            torch.from_numpy(prefix_key_mask),
            *branch_a,
            *branch_b,
        )
