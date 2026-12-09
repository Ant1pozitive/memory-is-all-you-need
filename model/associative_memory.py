"""MOSAIC: multi-timescale, interference-aware associative memory.

The implementation keeps address keys and payload values in separate tensors.
It uses precision-weighted (Bayesian/Kalman-style) updates, conflict splitting,
confidence-aware retrieval and utility-guided STM -> LTM consolidation.

This is an experimental architecture, not a claim of state-of-the-art performance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MemoryBankState:
    keys: torch.Tensor              # [B, N, D]
    values: torch.Tensor            # [B, N, D]
    key_precision: torch.Tensor     # [B, N, D]
    value_precision: torch.Tensor   # [B, N, D]
    occupancy: torch.Tensor         # [B, N], float in {0, 1}
    importance: torch.Tensor        # [B, N], EMA of read utility
    age: torch.Tensor               # [B, N], steps since last access/write
    ambiguity: torch.Tensor         # [B, N], accumulated address/value conflict

    def detach(self) -> "MemoryBankState":
        return MemoryBankState(**{
            name: getattr(self, name).detach()
            for name in self.__dataclass_fields__
        })


@dataclass
class MOSAICState:
    stm: MemoryBankState
    ltm: MemoryBankState
    last_read: torch.Tensor         # [B, D]
    last_confidence: torch.Tensor   # [B], calibrated retrieval confidence
    pending_key: torch.Tensor       # [B, H, D], optional key half of a pair
    pending_key_valid: torch.Tensor # [B], bool
    steps: int = 0

    def detach(self) -> "MOSAICState":
        return MOSAICState(
            stm=self.stm.detach(),
            ltm=self.ltm.detach(),
            last_read=self.last_read.detach(),
            last_confidence=self.last_confidence.detach(),
            pending_key=self.pending_key.detach(),
            pending_key_valid=self.pending_key_valid.detach(),
            steps=self.steps,
        )


class AssociativeMemoryBank(nn.Module):
    """Sparse key/value store with precision-aware writes and conflict splitting."""

    def __init__(
        self,
        slots: int,
        dim: int,
        heads: int,
        topk: int,
        match_threshold: float = 0.88,
        value_match_threshold: float = 0.20,
        base_write_precision: float = 2.0,
        ambiguity_penalty: float = 0.35,
        importance_decay: float = 0.995,
        age_penalty: float = 0.02,
    ) -> None:
        super().__init__()
        if slots < 1 or dim < 1 or heads < 1 or topk < 1:
            raise ValueError("slots, dim, heads and topk must be positive")
        if not 0.0 <= match_threshold <= 1.0:
            raise ValueError("match_threshold must be in [0, 1]")
        if not -1.0 <= value_match_threshold <= 1.0:
            raise ValueError("value_match_threshold must be in [-1, 1]")

        self.slots = slots
        self.dim = dim
        self.heads = heads
        self.topk = min(topk, slots)
        self.match_threshold = match_threshold
        self.value_match_threshold = value_match_threshold
        self.base_write_precision = base_write_precision
        self.ambiguity_penalty = ambiguity_penalty
        self.importance_decay = importance_decay
        self.age_penalty = age_penalty

        self.head_merge = nn.Linear(heads * dim, dim)
        self.read_norm = nn.LayerNorm(dim)

    def initial_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> MemoryBankState:
        shape = (batch_size, self.slots, self.dim)
        scalar_shape = (batch_size, self.slots)
        return MemoryBankState(
            keys=torch.zeros(shape, device=device, dtype=dtype),
            values=torch.zeros(shape, device=device, dtype=dtype),
            key_precision=torch.ones(shape, device=device, dtype=dtype),
            value_precision=torch.ones(shape, device=device, dtype=dtype),
            occupancy=torch.zeros(scalar_shape, device=device, dtype=dtype),
            importance=torch.zeros(scalar_shape, device=device, dtype=dtype),
            age=torch.zeros(scalar_shape, device=device, dtype=dtype),
            ambiguity=torch.zeros(scalar_shape, device=device, dtype=dtype),
        )

    def read(
        self,
        state: MemoryBankState,
        query_keys: torch.Tensor,
        beta: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, MemoryBankState]:
        """Read with sparse addressing, uncertainty and conflict-aware confidence.

        Args:
            state: current bank state.
            query_keys: [B, H, D].
            beta: [H] positive inverse temperatures.
        Returns:
            read: [B, D], weights: [B, H, N], confidence: [B], new state.
        """
        if query_keys.ndim != 3 or query_keys.shape[1:] != (self.heads, self.dim):
            raise ValueError(
                f"query_keys must have shape [B, {self.heads}, {self.dim}], "
                f"got {tuple(query_keys.shape)}"
            )

        query_keys = query_keys.to(dtype=state.keys.dtype)
        beta = beta.to(device=query_keys.device, dtype=query_keys.dtype)
        q = F.normalize(query_keys, dim=-1)
        k = F.normalize(state.keys, dim=-1)
        similarity = torch.einsum("bhd,bnd->bhn", q, k)

        precision = state.key_precision.clamp_min(1e-4)
        value_precision = state.value_precision.clamp_min(1e-4)
        precision_bias = 0.025 * (
            precision.log().mean(dim=-1) + value_precision.log().mean(dim=-1)
        )
        logits = (
            similarity * beta.view(1, self.heads, 1)
            + precision_bias.unsqueeze(1)
            - self.ambiguity_penalty * state.ambiguity.unsqueeze(1)
        )

        active = state.occupancy > 0.5
        logits = logits.masked_fill(~active.unsqueeze(1), -1e4)
        # Top-k truncation can hide a near-tied (k+1)-th memory. Estimate
        # address uniqueness against the full active bank before truncation.
        if self.slots >= 2:
            global_top2 = torch.topk(logits, k=2, dim=-1).values
            global_margin = (global_top2[..., 0] - global_top2[..., 1]).clamp_min(0.0)
            margin_confidence = (1.0 - torch.exp(-global_margin)).mean(dim=1)
        else:
            margin_confidence = torch.ones(
                query_keys.shape[0], device=query_keys.device, dtype=query_keys.dtype
            )
        active_count_for_margin = active.sum(dim=-1)
        margin_confidence = torch.where(
            active_count_for_margin <= 1,
            torch.ones_like(margin_confidence),
            margin_confidence,
        )
        k_sparse = min(self.topk, self.slots)
        top_values, top_indices = torch.topk(logits, k=k_sparse, dim=-1)
        top_active = torch.gather(
            active.unsqueeze(1).expand(-1, self.heads, -1), 2, top_indices
        )
        top_probs = torch.softmax(top_values, dim=-1) * top_active.to(logits.dtype)
        top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        weights = torch.zeros_like(logits).scatter(2, top_indices, top_probs)

        read_per_head = torch.einsum("bhn,bnd->bhd", weights, state.values)
        read = self.read_norm(self.head_merge(read_per_head.reshape(query_keys.shape[0], -1)))

        # Counterfactual influence: estimate how much the retrieved representation
        # would change if each selected slot were removed and the remaining weights
        # renormalized. Redundant memories receive less credit than unique memories.
        weighted_values = weights.unsqueeze(-1) * state.values.unsqueeze(1)
        full_read = weighted_values.sum(dim=2, keepdim=True)
        remaining_mass = (1.0 - weights).clamp_min(1e-4).unsqueeze(-1)
        read_without_slot = (full_read - weighted_values) / remaining_mass
        counterfactual_delta = torch.linalg.vector_norm(
            full_read - read_without_slot, dim=-1
        )
        support = similarity.clamp_min(0.0)
        counterfactual_utility = (weights * counterfactual_delta * support).mean(dim=1)
        has_memory = active.any(dim=-1)
        read = torch.where(has_memory.unsqueeze(-1), read, torch.zeros_like(read))

        entropy = -(weights * weights.clamp_min(1e-8).log()).sum(dim=-1)
        # Normalize entropy by the number of active candidates that actually
        # survived top-k. Using the full bank size would make a uniform top-k
        # distribution look artificially concentrated when the bank is large.
        selected_count = top_active.sum(dim=-1).clamp_min(2).to(entropy.dtype)
        concentration = (1.0 - entropy / selected_count.log()).clamp(0.0, 1.0).mean(dim=1)
        evidence = (weights * similarity).sum(dim=-1).mean(dim=1).clamp(0.0, 1.0)
        mean_weights = weights.mean(dim=1)
        selected_ambiguity = (mean_weights * state.ambiguity).sum(dim=-1)
        # Confidence is query-local: unrelated low-precision slots must not
        # lower confidence in a well-supported selected record.
        selected_precision = (
            mean_weights
            * 0.5 * (state.key_precision.mean(dim=-1) + state.value_precision.mean(dim=-1))
        ).sum(dim=-1)
        precision_confidence = selected_precision / (selected_precision + 1.0)
        confidence = (
            concentration
            * margin_confidence
            * evidence
            * precision_confidence
            * torch.exp(-4.0 * selected_ambiguity)
            * has_memory.to(entropy.dtype)
        ).clamp(0.0, 1.0)

        # Metadata is deliberately non-differentiable: it is bookkeeping, not content.
        with torch.no_grad():
            usage = weights.mean(dim=1).detach()
            touched = usage > 0.05
            age = state.age + 1.0
            age = torch.where(touched, torch.zeros_like(age), age)
            importance = (
                self.importance_decay * state.importance
                + (1.0 - self.importance_decay) * counterfactual_utility.detach()
            )
            ambiguity = state.ambiguity * 0.9995

        new_state = MemoryBankState(
            keys=state.keys,
            values=state.values,
            key_precision=state.key_precision,
            value_precision=state.value_precision,
            occupancy=state.occupancy,
            importance=importance,
            age=age,
            ambiguity=ambiguity,
        )
        return read, weights, confidence, new_state

    def _write_vectors(
        self,
        state: MemoryBankState,
        write_keys: torch.Tensor,
        write_values: torch.Tensor,
        write_gate: torch.Tensor,
        write_mask: torch.Tensor | None = None,
        observation_precision: torch.Tensor | None = None,
    ) -> Tuple[MemoryBankState, torch.Tensor]:
        """Write [B,D] vectors; exposed internally for consolidation as well."""
        batch_size = state.keys.shape[0]
        if write_mask is None:
            write_mask = torch.ones(batch_size, device=state.keys.device, dtype=torch.bool)
        else:
            write_mask = write_mask.to(device=state.keys.device, dtype=torch.bool)
        write_gate = write_gate.to(device=state.keys.device, dtype=state.keys.dtype).reshape(-1)
        effective_write = write_mask & (write_gate > 1e-4)

        write_keys = write_keys.to(device=state.keys.device, dtype=state.keys.dtype)
        write_values = write_values.to(device=state.values.device, dtype=state.values.dtype)
        normalized_key = F.normalize(write_keys, dim=-1)
        normalized_values_for_match = F.normalize(write_values, dim=-1)
        normalized_stored_keys = F.normalize(state.keys, dim=-1)
        normalized_stored_values = F.normalize(state.values, dim=-1)
        key_similarity = torch.einsum("bd,bnd->bn", normalized_key, normalized_stored_keys)
        value_similarity = torch.einsum(
            "bd,bnd->bn", normalized_values_for_match, normalized_stored_values
        )
        address_candidates = (state.occupancy > 0.5) & (key_similarity >= self.match_threshold)
        compatible_candidates = address_candidates & (value_similarity >= self.value_match_threshold)
        has_active = state.occupancy.sum(dim=-1) > 0.5
        has_compatible = compatible_candidates.any(dim=-1)

        # Search all address-compatible traces for a matching payload. Selecting
        # only the nearest key is wrong when one address legitimately has several
        # conflicting values: it would repeatedly allocate duplicate copies of
        # an already-existing variant.
        joint_match_score = key_similarity + value_similarity
        compatible_score = joint_match_score.masked_fill(~compatible_candidates, -1e4)
        compatible_index = compatible_score.argmax(dim=-1)
        conflict_score = key_similarity.masked_fill(state.occupancy <= 0.5, -2.0)
        best_similarity, conflict_index = conflict_score.max(dim=-1)
        merge_existing = has_compatible
        conflicting_address = has_active & (best_similarity >= self.match_threshold) & ~has_compatible

        free_mask = state.occupancy <= 0.5
        has_free = free_mask.any(dim=-1)
        free_index = free_mask.to(torch.int64).argmax(dim=-1)
        eviction_score = (
            state.importance
            + 0.005 * state.key_precision.mean(dim=-1).log1p()
            - self.age_penalty * torch.log1p(state.age)
        )
        eviction_score = eviction_score.masked_fill(free_mask, float("inf"))
        eviction_index = eviction_score.argmin(dim=-1)
        allocation_index = torch.where(has_free, free_index, eviction_index)
        target_index = torch.where(merge_existing, compatible_index, allocation_index)

        one_hot = F.one_hot(target_index, num_classes=self.slots).to(state.keys.dtype)
        one_hot = one_hot * effective_write.unsqueeze(-1).to(state.keys.dtype)
        target_key = state.keys.gather(
            1, target_index[:, None, None].expand(-1, 1, self.dim)
        ).squeeze(1)
        target_value = state.values.gather(
            1, target_index[:, None, None].expand(-1, 1, self.dim)
        ).squeeze(1)
        target_key_precision = state.key_precision.gather(
            1, target_index[:, None, None].expand(-1, 1, self.dim)
        ).squeeze(1)
        target_value_precision = state.value_precision.gather(
            1, target_index[:, None, None].expand(-1, 1, self.dim)
        ).squeeze(1)

        if observation_precision is None:
            observation_precision = (
                self.base_write_precision * write_gate.clamp(0.05, 1.0)
            )
        observation_precision = observation_precision.to(state.keys.dtype).reshape(-1).clamp_min(1e-3)
        obs = observation_precision.unsqueeze(-1)
        key_gain = obs / (target_key_precision + obs)
        value_gain = obs / (target_value_precision + obs)
        is_new = ~merge_existing
        key_gain = torch.where(is_new.unsqueeze(-1), torch.ones_like(key_gain), key_gain)
        value_gain = torch.where(is_new.unsqueeze(-1), torch.ones_like(value_gain), value_gain)

        updated_key = target_key + key_gain * (normalized_key - target_key)
        updated_value = target_value + value_gain * (write_values - target_value)
        updated_key_precision = torch.where(
            is_new.unsqueeze(-1), obs.expand_as(target_key_precision), target_key_precision + obs
        )
        updated_value_precision = torch.where(
            is_new.unsqueeze(-1), obs.expand_as(target_value_precision), target_value_precision + obs
        )

        keys = state.keys * (1.0 - one_hot.unsqueeze(-1)) + updated_key.unsqueeze(1) * one_hot.unsqueeze(-1)
        values = state.values * (1.0 - one_hot.unsqueeze(-1)) + updated_value.unsqueeze(1) * one_hot.unsqueeze(-1)
        key_precision = (
            state.key_precision * (1.0 - one_hot.unsqueeze(-1))
            + updated_key_precision.unsqueeze(1) * one_hot.unsqueeze(-1)
        )
        value_precision = (
            state.value_precision * (1.0 - one_hot.unsqueeze(-1))
            + updated_value_precision.unsqueeze(1) * one_hot.unsqueeze(-1)
        )

        with torch.no_grad():
            occupancy = torch.maximum(state.occupancy, one_hot)
            # read() advances slot age once per token; a write only resets its
            # target slot and must not count as a second elapsed time step.
            age = state.age * (1.0 - one_hot)
            importance = state.importance * 0.999
            importance = importance + 0.001 * one_hot
            ambiguity = state.ambiguity * 0.999
            conflict_one_hot = F.one_hot(conflict_index, num_classes=self.slots).to(state.keys.dtype)
            conflict_one_hot = conflict_one_hot * (
                conflicting_address & effective_write
            ).unsqueeze(-1).to(state.keys.dtype)
            ambiguity = ambiguity + 0.25 * conflict_one_hot + 0.10 * one_hot * (
                conflicting_address & effective_write
            ).unsqueeze(-1).to(state.keys.dtype)
            ambiguity = ambiguity.clamp(0.0, 1.0)

        new_state = MemoryBankState(
            keys=keys,
            values=values,
            key_precision=key_precision,
            value_precision=value_precision,
            occupancy=occupancy,
            importance=importance,
            age=age,
            ambiguity=ambiguity,
        )
        return new_state, one_hot

    def write(
        self,
        state: MemoryBankState,
        write_keys: torch.Tensor,
        write_values: torch.Tensor,
        write_gate: torch.Tensor,
        write_mask: torch.Tensor | None = None,
    ) -> Tuple[MemoryBankState, torch.Tensor]:
        if write_keys.ndim != 3 or write_values.ndim != 3:
            raise ValueError("write_keys and write_values must have shape [B, H, D]")
        return self._write_vectors(
            state,
            write_keys.mean(dim=1),
            write_values.mean(dim=1),
            write_gate,
            write_mask=write_mask,
        )

    def clear_slots(self, state: MemoryBankState, indices: torch.Tensor, mask: torch.Tensor) -> MemoryBankState:
        one_hot = F.one_hot(indices, num_classes=self.slots).to(state.keys.dtype)
        one_hot = one_hot * mask.unsqueeze(-1).to(state.keys.dtype)
        keep = 1.0 - one_hot
        return MemoryBankState(
            keys=state.keys * keep.unsqueeze(-1),
            values=state.values * keep.unsqueeze(-1),
            key_precision=state.key_precision * keep.unsqueeze(-1) + one_hot.unsqueeze(-1),
            value_precision=state.value_precision * keep.unsqueeze(-1) + one_hot.unsqueeze(-1),
            occupancy=state.occupancy * keep,
            importance=state.importance * keep,
            age=state.age * keep,
            ambiguity=state.ambiguity * keep,
        )


class MOSAICMemory(nn.Module):
    """Dual-timescale memory with conflict-aware writes and consolidation."""

    def __init__(self, cfg) -> None:
        super().__init__()
        mcfg = cfg.memory
        common = dict(
            dim=mcfg.dim,
            heads=mcfg.heads,
            topk=mcfg.topk,
            match_threshold=mcfg.match_threshold,
            value_match_threshold=mcfg.value_match_threshold,
            base_write_precision=mcfg.base_write_precision,
            ambiguity_penalty=mcfg.ambiguity_penalty,
        )
        self.stm = AssociativeMemoryBank(slots=mcfg.stm_slots, **common)
        self.ltm = AssociativeMemoryBank(
            slots=mcfg.ltm_slots,
            **{**common, "base_write_precision": mcfg.base_write_precision * 1.5},
        )
        self.consolidation_interval = mcfg.consolidation_interval
        self.consolidation_topk = mcfg.consolidation_topk
        self.consolidation_min_importance = mcfg.consolidation_min_importance
        self.ltm_write_gate = mcfg.ltm_write_gate

    def initial_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> MOSAICState:
        return MOSAICState(
            stm=self.stm.initial_state(batch_size, device, dtype),
            ltm=self.ltm.initial_state(batch_size, device, dtype),
            last_read=torch.zeros(batch_size, self.stm.dim, device=device, dtype=dtype),
            last_confidence=torch.zeros(batch_size, device=device, dtype=dtype),
            pending_key=torch.zeros(batch_size, self.stm.heads, self.stm.dim, device=device, dtype=dtype),
            pending_key_valid=torch.zeros(batch_size, device=device, dtype=torch.bool),
            steps=0,
        )

    def read(
        self, state: MOSAICState, query_keys: torch.Tensor, beta: torch.Tensor
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, MOSAICState
    ]:
        stm_read, stm_weights, stm_conf, stm_state = self.stm.read(state.stm, query_keys, beta)
        ltm_read, ltm_weights, ltm_conf, ltm_state = self.ltm.read(state.ltm, query_keys, beta)
        total_conf = stm_conf + ltm_conf
        fused = (
            stm_read * stm_conf.unsqueeze(-1) + ltm_read * ltm_conf.unsqueeze(-1)
        ) / total_conf.unsqueeze(-1).clamp_min(1e-8)
        fused = torch.where(total_conf.unsqueeze(-1) > 1e-8, fused, torch.zeros_like(fused))
        # Independent stores can provide complementary evidence, but the
        # aggregate confidence is bounded. The scalar is exposed to the model
        # rather than hidden in vector magnitude, which LayerNorm could erase.
        fused_confidence = total_conf.clamp(0.0, 1.0)
        new_state = MOSAICState(
            stm=stm_state, ltm=ltm_state, last_read=fused,
            last_confidence=fused_confidence,
            pending_key=state.pending_key, pending_key_valid=state.pending_key_valid,
            steps=state.steps,
        )
        return fused, stm_weights, ltm_weights, stm_conf, ltm_conf, fused_confidence, new_state

    def write(
        self,
        state: MOSAICState,
        write_keys: torch.Tensor,
        write_values: torch.Tensor,
        write_gate: torch.Tensor,
        write_mask: torch.Tensor | None = None,
    ) -> Tuple[MOSAICState, torch.Tensor]:
        stm_state, write_weights = self.stm.write(
            state.stm, write_keys, write_values, write_gate, write_mask=write_mask
        )
        return MOSAICState(
            stm=stm_state,
            ltm=state.ltm,
            last_read=state.last_read,
            last_confidence=state.last_confidence,
            pending_key=state.pending_key,
            pending_key_valid=state.pending_key_valid,
            steps=state.steps,
        ), write_weights

    def consolidate(self, state: MOSAICState) -> MOSAICState:
        """Move high-utility STM traces into LTM, preserving precision and conflicts."""
        stm_state = state.stm
        ltm_state = state.ltm
        n_transfer = min(self.consolidation_topk, self.stm.slots)
        utility = (
            stm_state.importance
            + 0.01 * torch.log1p(stm_state.key_precision.mean(dim=-1))
            - 0.5 * stm_state.ambiguity
        )
        eligible = (
            (stm_state.occupancy > 0.5)
            & (stm_state.importance >= self.consolidation_min_importance)
        )
        utility = utility.masked_fill(~eligible, -1e4)
        _, indices = torch.topk(utility, k=n_transfer, dim=-1)
        selected_utility = utility.gather(1, indices)
        selected_mask = selected_utility > -1e3

        for rank in range(n_transfer):
            index = indices[:, rank]
            mask = selected_mask[:, rank]
            key = stm_state.keys.gather(1, index[:, None, None].expand(-1, 1, self.stm.dim)).squeeze(1)
            value = stm_state.values.gather(1, index[:, None, None].expand(-1, 1, self.stm.dim)).squeeze(1)
            precision = stm_state.key_precision.gather(
                1, index[:, None, None].expand(-1, 1, self.stm.dim)
            ).squeeze(1).mean(dim=-1)
            gate = mask.to(key.dtype) * self.ltm_write_gate
            ltm_state, _ = self.ltm._write_vectors(
                ltm_state,
                key,
                value,
                gate,
                write_mask=mask,
                observation_precision=(precision * 0.5).clamp_min(0.1),
            )
            stm_state = self.stm.clear_slots(stm_state, index, mask)

        return MOSAICState(
            stm=stm_state,
            ltm=ltm_state,
            last_read=state.last_read,
            last_confidence=state.last_confidence,
            pending_key=state.pending_key,
            pending_key_valid=state.pending_key_valid,
            steps=state.steps,
        )

    def step_complete(self, state: MOSAICState) -> MOSAICState:
        steps = state.steps + 1
        updated = MOSAICState(
            stm=state.stm,
            ltm=state.ltm,
            last_read=state.last_read,
            last_confidence=state.last_confidence,
            pending_key=state.pending_key,
            pending_key_valid=state.pending_key_valid,
            steps=steps,
        )
        if self.consolidation_interval > 0 and steps % self.consolidation_interval == 0:
            updated = self.consolidate(updated)
        return updated
