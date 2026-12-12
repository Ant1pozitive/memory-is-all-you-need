"""Mechanism benchmark for Recursive Predictive-State Memory.

This benchmark reports implementation invariants, not task-level superiority.
It checks streaming/chunk equivalence, finite predictive-closure diagnostics,
finite-vocabulary counterexample search, bounded basis refinement, and state size.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import BaseConfig
from model.memnet import MemNet


def make_config(seed: int, basis_slots: int, residual_slots: int) -> BaseConfig:
    cfg = BaseConfig()
    cfg.seed = seed
    cfg.device = "cpu"
    cfg.model.vocab_size = 24
    cfg.model.embed_dim = 32
    cfg.model.hidden_dim = 64
    cfg.model.num_layers = 1
    cfg.model.num_heads_attn = 4
    cfg.model.max_seq_len = 128
    cfg.memory.architecture = "rpsm"
    cfg.memory.dim = 16
    cfg.memory.heads = 4
    cfg.memory.topk = 4
    cfg.memory.rpsm_basis_slots = basis_slots
    cfg.memory.rpsm_residual_slots = residual_slots
    cfg.memory.rpsm_counterexample_threshold = 0.10
    cfg.memory.rpsm_counterexample_expansion = True
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--basis-slots", type=int, default=16)
    parser.add_argument("--residual-slots", type=int, default=4)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    cfg = make_config(args.seed, args.basis_slots, args.residual_slots)
    model = MemNet(cfg).eval()

    # Support history: four key/value pairs. Only value positions commit bindings.
    history = torch.tensor([[1, 5, 2, 6, 3, 7, 4, 8, 9, 10, 11, 12]])
    write_mask = torch.zeros_like(history, dtype=torch.bool)
    write_mask[:, 1::2] = True
    key_mask = torch.zeros_like(history, dtype=torch.bool)
    key_mask[:, ::2] = True
    with torch.no_grad():
        _, _, _, state = model(
            history,
            write_mask=write_mask,
            write_key_mask=key_mask,
            return_state=True,
        )

    # Full pass and streamed pass must implement the same recursive operator.
    continuation = torch.tensor([[13, 14, 15, 16, 17]])
    with torch.no_grad():
        full_logits, _, _, full_state = model(
            torch.cat([history, continuation], dim=1),
            write_mask=torch.cat([write_mask, torch.zeros_like(continuation, dtype=torch.bool)], dim=1),
            write_key_mask=torch.cat([key_mask, torch.zeros_like(continuation, dtype=torch.bool)], dim=1),
            return_state=True,
        )
        chunk_logits, _, _, chunk_state = model(
            continuation,
            memory_state=state.clone(),
            write_mask=torch.zeros_like(continuation, dtype=torch.bool),
            return_state=True,
        )
    stream_error = (full_logits[:, history.shape[1] :] - chunk_logits).abs().max().item()
    core_error = (full_state.core - chunk_state.core).abs().max().item()

    # Exhaustive finite-vocabulary search for a query where the compressed state
    # differs most from the causal full-context reference.
    counterexample = model.find_counterexample(history, state, candidates=None)
    expanded_state, expansion_diag = model.refine_with_counterexample(state.clone(), counterexample)
    best_kl = float(counterexample["kl"].max().item())
    worst_token = int(counterexample["token"][0].item())
    candidate_kl = counterexample["candidate_kl"]
    min_kl = float(candidate_kl.min().item())

    before = int(state.basis_active.sum().item())
    after = int(expanded_state.basis_active.sum().item())
    capacity = int(expanded_state.basis_active.numel())
    report = {
        "benchmark_type": "rpsm_mechanism_and_counterexample_search_not_task_leaderboard",
        "seed": args.seed,
        "architecture": "rpsm",
        "streaming_equivalence": {
            "max_logit_abs_error": stream_error,
            "max_core_abs_error": core_error,
        },
        "finite_vocabulary_counterexample_search": {
            "candidate_count": cfg.model.vocab_size,
            "worst_query_token": worst_token,
            "max_teacher_student_kl": best_kl,
            "min_teacher_student_kl": min_kl,
            "expansion_insertions": int(expansion_diag["expanded"].sum().item()),
            "counterexample_threshold": cfg.memory.rpsm_counterexample_threshold,
        },
        "basis_capacity": {
            "active_before": before,
            "active_after": after,
            "capacity": capacity,
            "residual_capacity": args.residual_slots,
        },
        "interpretation": [
            "Streaming equivalence checks that chunking does not change the implemented recurrence.",
            "Finite-vocabulary search is exhaustive only over the supplied token vocabulary, not all possible natural-language queries.",
            "Basis expansion is a bounded refinement operation; no generalization guarantee follows from one counterexample.",
        ],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
