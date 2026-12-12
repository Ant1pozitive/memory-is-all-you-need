"""Recursive Predictive-State Memory (RPSM).

RPSM keeps a bounded predictive state rather than a growing token cache.  The
state consists of (1) a recurrent predictive core, (2) an adaptively allocated
key/value basis, and (3) a bounded residual ring for innovations that the core
has not yet absorbed.

The implementation is an *approximate learned predictive-state model*.  It is
not an exact finite predictive state for arbitrary data-generating processes.
Exactness is available only in the finite-state / finite-rank cases described
in RESEARCH_NOTES.md.  Counterexample-guided expansion is a bounded heuristic
refinement driven by disagreement with a causal full-context teacher.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RPSMState:
    core: torch.Tensor                 # [B, D]
    basis_keys: torch.Tensor           # [B, H, K, D]
    basis_values: torch.Tensor         # [B, H, K, D]
    basis_active: torch.Tensor         # [B, H, K], bool
    basis_age: torch.Tensor            # [B, H, K], steps since last write
    basis_usage: torch.Tensor          # [B, H, K], retrieval EMA/count
    residual_keys: torch.Tensor        # [B, R, D]
    residual_values: torch.Tensor      # [B, R, D]
    residual_active: torch.Tensor      # [B, R], bool
    residual_age: torch.Tensor         # [B, R]
    residual_pointer: torch.Tensor     # [B], next ring position
    last_read: torch.Tensor            # [B, D]
    last_confidence: torch.Tensor      # [B]
    pending_key: torch.Tensor          # [B, H, D]
    pending_key_valid: torch.Tensor   # [B], bool
    steps: int = 0
    counterexamples: torch.Tensor | None = None  # [B], cumulative insertions

    def detach(self) -> "RPSMState":
        values = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            values[name] = value.detach() if torch.is_tensor(value) else value
        return RPSMState(**values)

    def clone(self) -> "RPSMState":
        """Clone a state for counterfactual branches without detaching gradients."""
        values = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            values[name] = value.clone() if torch.is_tensor(value) else value
        return RPSMState(**values)

    @property
    def active_basis(self) -> torch.Tensor:
        return self.basis_active.sum(dim=(-1, -2))

    @property
    def active_residuals(self) -> torch.Tensor:
        return self.residual_active.sum(dim=-1)


class RecursivePredictiveStateMemory(nn.Module):
    """Bounded recurrent predictive memory with adaptive basis refinement."""

    def __init__(
        self,
        dim: int,
        heads: int,
        event_dim: int,
        basis_slots: int = 64,
        residual_slots: int = 8,
        topk: int = 8,
        match_threshold: float = 0.90,
        value_match_threshold: float = 0.55,
        surprise_threshold: float = 0.75,
        age_penalty: float = 0.20,
        counterexample_threshold: float = 0.20,
    ) -> None:
        super().__init__()
        if min(dim, heads, event_dim, basis_slots, topk) < 1:
            raise ValueError("dim, heads, event_dim, basis_slots and topk must be positive")
        if residual_slots < 0:
            raise ValueError("residual_slots must be non-negative")
        if not -1.0 <= match_threshold <= 1.0:
            raise ValueError("match_threshold must be in [-1, 1]")
        if not -1.0 <= value_match_threshold <= 1.0:
            raise ValueError("value_match_threshold must be in [-1, 1]")
        if surprise_threshold < 0 or age_penalty < 0 or counterexample_threshold < 0:
            raise ValueError("thresholds and penalties must be non-negative")

        self.dim = int(dim)
        self.heads = int(heads)
        self.event_dim = int(event_dim)
        self.basis_slots = int(basis_slots)
        self.residual_slots = int(residual_slots)
        self.topk = min(int(topk), self.basis_slots)
        self.match_threshold = float(match_threshold)
        self.value_match_threshold = float(value_match_threshold)
        self.surprise_threshold = float(surprise_threshold)
        self.counterexample_threshold = float(counterexample_threshold)

        self.event_projection = nn.Linear(event_dim, dim)
        self.core_gru = nn.GRUCell(2 * dim, dim)
        self.core_predictor = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.core_to_read = nn.Linear(dim, dim, bias=False)
        self.residual_key_projection = nn.Linear(dim, dim, bias=False)
        self.residual_value_projection = nn.Linear(dim, dim, bias=False)
        self.residual_fusion = nn.Sequential(
            nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, 1)
        )
        # Store an unconstrained parameter but initialize softplus(raw) to the
        # requested non-negative penalty, rather than silently changing it.
        if age_penalty > 0:
            raw_age = torch.log(torch.expm1(torch.tensor(float(age_penalty))))
        else:
            raw_age = torch.tensor(-20.0)
        self.raw_age_penalty = nn.Parameter(raw_age)
        self.raw_temperature = nn.Parameter(torch.tensor(2.0))
        self.raw_residual_scale = nn.Parameter(torch.tensor(-1.5))

    def initial_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> RPSMState:
        device = torch.device(device)
        b, h, k, d, r = (
            batch_size, self.heads, self.basis_slots, self.dim, self.residual_slots
        )
        return RPSMState(
            core=torch.zeros(b, d, device=device, dtype=dtype),
            basis_keys=torch.zeros(b, h, k, d, device=device, dtype=dtype),
            basis_values=torch.zeros(b, h, k, d, device=device, dtype=dtype),
            basis_active=torch.zeros(b, h, k, device=device, dtype=torch.bool),
            basis_age=torch.zeros(b, h, k, device=device, dtype=torch.float32),
            basis_usage=torch.zeros(b, h, k, device=device, dtype=torch.float32),
            residual_keys=torch.zeros(b, r, d, device=device, dtype=dtype),
            residual_values=torch.zeros(b, r, d, device=device, dtype=dtype),
            residual_active=torch.zeros(b, r, device=device, dtype=torch.bool),
            residual_age=torch.zeros(b, r, device=device, dtype=torch.float32),
            residual_pointer=torch.zeros(b, device=device, dtype=torch.long),
            last_read=torch.zeros(b, d, device=device, dtype=dtype),
            last_confidence=torch.zeros(b, device=device, dtype=torch.float32),
            pending_key=torch.zeros(b, h, d, device=device, dtype=dtype),
            pending_key_valid=torch.zeros(b, device=device, dtype=torch.bool),
            steps=0,
            counterexamples=torch.zeros(b, device=device, dtype=torch.long),
        )

    def read(
        self,
        state: RPSMState,
        query_keys: torch.Tensor,
        beta: torch.Tensor | float | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, RPSMState, Dict[str, torch.Tensor]]:
        if query_keys.ndim != 3 or query_keys.shape[1:] != (self.heads, self.dim):
            raise ValueError(
                f"query_keys must have shape [B,{self.heads},{self.dim}]"
            )
        if beta is None:
            temperature = F.softplus(self.raw_temperature).clamp(1.0, 30.0)
        else:
            temperature = torch.as_tensor(beta, device=query_keys.device, dtype=query_keys.dtype)
            if temperature.ndim == 1:
                temperature = temperature.view(1, self.heads, 1)
            elif temperature.ndim == 0:
                pass
        query = F.normalize(query_keys, dim=-1, eps=1e-8)
        basis = F.normalize(state.basis_keys, dim=-1, eps=1e-8)
        similarity = torch.einsum("bhd,bhkd->bhk", query, basis)
        age_cost = F.softplus(self.raw_age_penalty) * torch.log1p(state.basis_age)
        scores = similarity * temperature - age_cost
        scores = scores.masked_fill(~state.basis_active, -1e4)

        active_count = state.basis_active.sum(dim=-1)
        selected_count = min(self.topk, self.basis_slots)
        top_scores, top_indices = scores.topk(selected_count, dim=-1)
        top_active = state.basis_active.gather(-1, top_indices)
        top_scores = top_scores.masked_fill(~top_active, -1e4)
        weights = torch.softmax(top_scores, dim=-1) * top_active.to(top_scores.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        selected_values = state.basis_values.gather(
            2, top_indices.unsqueeze(-1).expand(-1, -1, -1, self.dim)
        )
        per_head_read = (weights.unsqueeze(-1) * selected_values).sum(dim=2)
        basis_read = per_head_read.mean(dim=1)

        masked_similarity = similarity.masked_fill(~state.basis_active, -2.0)
        ordered = masked_similarity.topk(min(2, self.basis_slots), dim=-1).values
        best = ordered[..., 0]
        if self.basis_slots > 1:
            second = ordered[..., 1]
        else:
            second = torch.full_like(best, -1.0)
        margin = (best - second).clamp_min(0.0)
        nonempty = active_count > 0
        address_evidence = torch.sigmoid((best - 0.25) * 8.0)
        uniqueness = 0.25 + 0.75 * torch.sigmoid((margin - 0.03) * 12.0)
        basis_conf = (address_evidence * uniqueness * nonempty).mean(dim=-1)

        residual_read, residual_conf, residual_weights = self._read_residual(
            state, query.mean(dim=1)
        )
        residual_gate = torch.sigmoid(
            self.residual_fusion(torch.cat([basis_read, residual_read, state.core], dim=-1))
        ).squeeze(-1)
        residual_gate = residual_gate * residual_conf * torch.sigmoid(self.raw_residual_scale)
        core_read = self.core_to_read(state.core)
        read_vec = basis_read + residual_gate.unsqueeze(-1) * residual_read + core_read
        confidence = torch.maximum(basis_conf, residual_conf * residual_gate)
        confidence = confidence.clamp(0.0, 1.0)

        usage_delta = torch.zeros_like(state.basis_usage)
        usage_delta = usage_delta.scatter_add(2, top_indices, weights.detach())
        usage = state.basis_usage + usage_delta

        new_state = RPSMState(
            core=state.core,
            basis_keys=state.basis_keys,
            basis_values=state.basis_values,
            basis_active=state.basis_active,
            basis_age=state.basis_age,
            basis_usage=usage,
            residual_keys=state.residual_keys,
            residual_values=state.residual_values,
            residual_active=state.residual_active,
            residual_age=state.residual_age,
            residual_pointer=state.residual_pointer,
            last_read=read_vec,
            last_confidence=confidence,
            pending_key=state.pending_key,
            pending_key_valid=state.pending_key_valid,
            steps=state.steps,
            counterexamples=state.counterexamples,
        )
        diagnostics = {
            "read_weights": weights,
            "basis_confidence": basis_conf,
            "residual_confidence": residual_conf,
            "residual_weights": residual_weights,
            "basis_occupancy": state.basis_active.float().mean(dim=(-1, -2)),
            "residual_occupancy": state.residual_active.float().mean(dim=-1),
        }
        return read_vec, confidence, new_state, diagnostics

    def _read_residual(
        self, state: RPSMState, query: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = query.shape[0]
        if self.residual_slots == 0:
            zeros = query.new_zeros(batch_size, self.dim)
            return zeros, query.new_zeros(batch_size), query.new_zeros(batch_size, 0)
        q = F.normalize(query, dim=-1, eps=1e-8)
        k = F.normalize(state.residual_keys, dim=-1, eps=1e-8)
        sim = torch.einsum("bd,brd->br", q, k)
        scores = 8.0 * sim - 0.1 * torch.log1p(state.residual_age)
        scores = scores.masked_fill(~state.residual_active, -1e4)
        weights = torch.softmax(scores, dim=-1) * state.residual_active.to(scores.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        read = (weights.unsqueeze(-1) * state.residual_values).sum(dim=1)
        active_count = state.residual_active.sum(dim=-1)
        max_sim = sim.masked_fill(~state.residual_active, -2.0).max(dim=-1).values
        confidence = torch.sigmoid((max_sim - 0.2) * 8.0) * (active_count > 0)
        return read, confidence, weights

    def write(
        self,
        state: RPSMState,
        write_keys: torch.Tensor,
        write_values: torch.Tensor,
        write_gate: torch.Tensor | None = None,
        write_mask: torch.Tensor | None = None,
        force_expand: torch.Tensor | None = None,
    ) -> Tuple[RPSMState, Dict[str, torch.Tensor]]:
        if write_keys.shape != write_values.shape or write_keys.ndim != 3:
            raise ValueError("write_keys/write_values must have identical [B,H,D] shapes")
        batch_size = write_keys.shape[0]
        if write_keys.shape[1:] != (self.heads, self.dim):
            raise ValueError(f"write tensors must end in {(self.heads, self.dim)}")
        if write_mask is None:
            mask = torch.ones(batch_size, device=write_keys.device, dtype=torch.bool)
        else:
            if write_mask.shape != (batch_size,):
                raise ValueError("write_mask must have shape [B]")
            mask = write_mask.to(device=write_keys.device, dtype=torch.bool)
        if force_expand is None:
            force = torch.zeros_like(mask)
        else:
            if force_expand.shape != (batch_size,):
                raise ValueError("force_expand must have shape [B]")
            force = force_expand.to(device=write_keys.device, dtype=torch.bool)
        if write_gate is None:
            gates = torch.ones(batch_size, self.heads, device=write_keys.device)
        else:
            gates = write_gate.to(device=write_keys.device, dtype=torch.float32)
            if gates.ndim == 1:
                gates = gates.unsqueeze(-1).expand(-1, self.heads)
            if gates.shape != (batch_size, self.heads):
                raise ValueError("write_gate must have shape [B] or [B,H]")
            gates = gates.clamp(0.0, 1.0)

        keys = F.normalize(write_keys, dim=-1, eps=1e-8)
        values = write_values
        active = state.basis_active
        active_count = active.sum(dim=-1)

        # Find the closest address and test payload compatibility independently.
        normalized_basis = F.normalize(state.basis_keys, dim=-1, eps=1e-8)
        similarities = torch.einsum("bhd,bhkd->bhk", keys, normalized_basis)
        similarities = similarities.masked_fill(~active, -2.0)
        best_similarity, best_index = similarities.max(dim=-1)
        best_key = state.basis_keys.gather(
            2, best_index[..., None, None].expand(-1, -1, 1, self.dim)
        ).squeeze(2)
        best_value = state.basis_values.gather(
            2, best_index[..., None, None].expand(-1, -1, 1, self.dim)
        ).squeeze(2)
        payload_similarity = F.cosine_similarity(best_value, values, dim=-1, eps=1e-8)
        has_active = active_count > 0

        merge = (
            mask[:, None]
            & has_active
            & (best_similarity >= self.match_threshold)
            & (payload_similarity >= self.value_match_threshold)
            & ~force[:, None]
        )
        expand = mask[:, None] & ~merge

        # Allocate the first free basis position; if the basis is full, evict the
        # least-supported/oldest trace into the bounded residual channel.
        free_mask = ~active
        has_free = free_mask.any(dim=-1)
        free_index = free_mask.to(torch.int64).argmax(dim=-1)
        eviction_score = state.basis_usage / (1.0 + state.basis_age)
        evict_index = eviction_score.argmin(dim=-1)
        allocation_index = torch.where(has_free, free_index, evict_index)
        merge_hot = F.one_hot(best_index, num_classes=self.basis_slots).to(values.dtype)
        merge_hot = merge_hot * merge.unsqueeze(-1).to(values.dtype)
        expand_hot = F.one_hot(allocation_index, num_classes=self.basis_slots).to(values.dtype)
        expand_hot = expand_hot * expand.unsqueeze(-1).to(values.dtype)

        old_at_best_key = best_key
        old_at_best_value = best_value
        gate = gates.unsqueeze(-1).to(values.dtype)
        merged_key = F.normalize(
            old_at_best_key * (1.0 - gate) + keys * gate, dim=-1, eps=1e-8
        )
        merged_value = old_at_best_value * (1.0 - gate) + values * gate
        old_at_alloc_key = state.basis_keys.gather(
            2, allocation_index[..., None, None].expand(-1, -1, 1, self.dim)
        ).squeeze(2)
        old_at_alloc_value = state.basis_values.gather(
            2, allocation_index[..., None, None].expand(-1, -1, 1, self.dim)
        ).squeeze(2)

        basis_keys = (
            state.basis_keys
            + merge_hot.unsqueeze(-1) * (merged_key.unsqueeze(2) - old_at_best_key.unsqueeze(2))
            + expand_hot.unsqueeze(-1) * (keys.unsqueeze(2) - old_at_alloc_key.unsqueeze(2))
        )
        basis_values = (
            state.basis_values
            + merge_hot.unsqueeze(-1) * (merged_value.unsqueeze(2) - old_at_best_value.unsqueeze(2))
            + expand_hot.unsqueeze(-1) * (values.unsqueeze(2) - old_at_alloc_value.unsqueeze(2))
        )
        active_new = active | expand_hot.bool()
        reset_hot = (merge_hot + expand_hot).clamp(0.0, 1.0)
        ages = state.basis_age * (1.0 - reset_hot)
        usage = state.basis_usage + merge_hot.float()
        usage = usage * (1.0 - expand_hot)

        evicted_heads = expand & ~has_free
        evicted_keys = old_at_alloc_key
        evicted_values = old_at_alloc_value
        evicted_count = evicted_heads.float().sum(dim=-1, keepdim=True)
        do_evict = evicted_count.squeeze(-1) > 0
        residual_keys = state.residual_keys
        residual_values = state.residual_values
        residual_active = state.residual_active
        residual_age = state.residual_age
        residual_pointer = state.residual_pointer
        if self.residual_slots > 0:
            weights = evicted_heads.float().unsqueeze(-1)
            aggregate_key = (evicted_keys * weights).sum(dim=1) / evicted_count.clamp_min(1.0)
            aggregate_value = (evicted_values * weights).sum(dim=1) / evicted_count.clamp_min(1.0)
            residual_keys = residual_keys.clone()
            residual_values = residual_values.clone()
            residual_active = residual_active.clone()
            residual_age = residual_age.clone()
            residual_pointer = residual_pointer.clone()
            batch_indices = torch.arange(batch_size, device=write_keys.device)
            positions = residual_pointer
            residual_keys[batch_indices[do_evict], positions[do_evict]] = aggregate_key[do_evict]
            residual_values[batch_indices[do_evict], positions[do_evict]] = aggregate_value[do_evict]
            residual_active[batch_indices[do_evict], positions[do_evict]] = True
            residual_age[batch_indices[do_evict], positions[do_evict]] = 0.0
            residual_pointer = torch.where(
                do_evict, (residual_pointer + 1) % self.residual_slots, residual_pointer
            )

        new_state = RPSMState(
            core=state.core,
            basis_keys=basis_keys,
            basis_values=basis_values,
            basis_active=active_new,
            basis_age=ages,
            basis_usage=usage,
            residual_keys=residual_keys,
            residual_values=residual_values,
            residual_active=residual_active,
            residual_age=residual_age,
            residual_pointer=residual_pointer,
            last_read=state.last_read,
            last_confidence=state.last_confidence,
            pending_key=state.pending_key,
            pending_key_valid=state.pending_key_valid,
            steps=state.steps,
            counterexamples=state.counterexamples,
        )
        return new_state, {
            "expanded": expand.float(),
            "merged": merge.float(),
            "evicted": evicted_heads.float(),
            "novelty": 1.0 - best_similarity.clamp_min(0.0),
            "basis_occupancy": active_new.float().mean(dim=(-1, -2)),
        }

    def advance(self, state: RPSMState, event: torch.Tensor) -> Tuple[RPSMState, Dict[str, torch.Tensor]]:
        """Apply one recursive predictive-state update and retain unexplained residuals."""
        if event.ndim != 2 or event.shape[-1] != self.event_dim:
            raise ValueError(f"event must have shape [B,{self.event_dim}]")
        projected = self.event_projection(event)
        predicted = self.core_predictor(state.core)
        innovation = projected - predicted
        surprise = innovation.norm(dim=-1) / (self.dim ** 0.5)
        core_input = torch.cat([projected, state.last_read], dim=-1)
        core = self.core_gru(core_input, state.core)

        basis_age = state.basis_age + state.basis_active.float()
        residual_age = state.residual_age + state.residual_active.float()
        residual_keys = state.residual_keys.clone()
        residual_values = state.residual_values.clone()
        residual_active = state.residual_active.clone()
        residual_pointer = state.residual_pointer.clone()
        residual_written = torch.zeros_like(surprise)
        if self.residual_slots > 0:
            residual_key = F.normalize(self.residual_key_projection(innovation), dim=-1, eps=1e-8)
            residual_value = self.residual_value_projection(projected)
            store_mask = surprise.detach() > self.surprise_threshold
            batch_indices = torch.arange(event.shape[0], device=event.device)
            positions = residual_pointer
            residual_keys = residual_keys.clone()
            residual_values = residual_values.clone()
            residual_active = residual_active.clone()
            residual_age = residual_age.clone()
            residual_keys[batch_indices[store_mask], positions[store_mask]] = residual_key[store_mask]
            residual_values[batch_indices[store_mask], positions[store_mask]] = residual_value[store_mask]
            residual_active[batch_indices[store_mask], positions[store_mask]] = True
            residual_age[batch_indices[store_mask], positions[store_mask]] = 0.0
            residual_pointer = torch.where(
                store_mask, (residual_pointer + 1) % self.residual_slots, residual_pointer
            )
            residual_written = store_mask.to(surprise.dtype)

        new_state = RPSMState(
            core=core,
            basis_keys=state.basis_keys,
            basis_values=state.basis_values,
            basis_active=state.basis_active,
            basis_age=basis_age,
            basis_usage=state.basis_usage,
            residual_keys=residual_keys,
            residual_values=residual_values,
            residual_active=residual_active,
            residual_age=residual_age,
            residual_pointer=residual_pointer,
            last_read=state.last_read,
            last_confidence=state.last_confidence,
            pending_key=state.pending_key,
            pending_key_valid=state.pending_key_valid,
            steps=state.steps + 1,
            counterexamples=state.counterexamples,
        )
        return new_state, {
            "surprise": surprise,
            "innovation": innovation,
            "residual_written": residual_written,
        }

    def counterexample_mask(
        self, divergence: torch.Tensor, supervised_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the bounded-refinement mask for teacher/student disagreement."""
        mask = divergence.detach() > self.counterexample_threshold
        if supervised_mask is not None:
            if supervised_mask.shape != divergence.shape:
                raise ValueError("supervised_mask must match divergence shape")
            mask = mask & supervised_mask.to(device=divergence.device, dtype=torch.bool)
        return mask

    def expand_from_counterexample(
        self,
        state: RPSMState,
        query_keys: torch.Tensor,
        correction_values: torch.Tensor,
        expand_mask: torch.Tensor,
    ) -> Tuple[RPSMState, Dict[str, torch.Tensor]]:
        """Refine the basis using teacher/student disagreement on a query.

        ``correction_values`` is a learned projection of the teacher-minus-student
        predictive distribution.  This is a bounded, data-driven refinement, not
        a guarantee that every possible counterexample is found.
        """
        new_state, diagnostics = self.write(
            state,
            query_keys,
            correction_values,
            write_gate=torch.ones(
                query_keys.shape[0], self.heads, device=query_keys.device,
                dtype=query_keys.dtype,
            ),
            write_mask=expand_mask,
            force_expand=expand_mask,
        )
        counterexamples = state.counterexamples
        if counterexamples is None:
            counterexamples = torch.zeros(
                query_keys.shape[0], device=query_keys.device, dtype=torch.long
            )
        counterexamples = counterexamples + expand_mask.long()
        new_state = RPSMState(
            **{
                name: getattr(new_state, name)
                for name in new_state.__dataclass_fields__
                if name != "counterexamples"
            },
            counterexamples=counterexamples,
        )
        return new_state, diagnostics

    @staticmethod
    def step_complete(state: RPSMState) -> RPSMState:
        return RPSMState(
            **{
                name: getattr(state, name)
                for name in state.__dataclass_fields__
                if name != "steps"
            },
            steps=state.steps + 1,
        )
