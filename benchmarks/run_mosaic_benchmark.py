"""Deterministic microbenchmarks for MOSAIC's retrieval and conflict handling.

This is a mechanism-level benchmark, not a trained-model leaderboard result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from model.associative_memory import AssociativeMemoryBank


def repeated(x: torch.Tensor, heads: int) -> torch.Tensor:
    return x.unsqueeze(1).expand(-1, heads, -1).contiguous()


def clean_retrieval_benchmark(
    n_items: int = 48,
    dim: int = 64,
    heads: int = 4,
    noise_std: float = 0.08,
    seed: int = 123,
) -> dict:
    torch.manual_seed(seed)
    bank = AssociativeMemoryBank(
        slots=n_items,
        dim=dim,
        heads=heads,
        topk=min(4, n_items),
        match_threshold=0.88,
        value_match_threshold=0.15,
    )
    state = bank.initial_state(1, torch.device("cpu"), torch.float32)
    keys = F.normalize(torch.randn(n_items, dim), dim=-1)
    values = torch.randn(n_items, dim)

    for index in range(n_items):
        state, _ = bank.write(
            state,
            repeated(keys[index : index + 1], heads),
            repeated(values[index : index + 1], heads),
            torch.ones(1),
        )

    queries = F.normalize(keys + noise_std * torch.randn_like(keys), dim=-1)
    baseline_predictions = []
    mosaic_predictions = []
    beta = torch.ones(heads) * 12.0
    for query in queries:
        q = repeated(query.unsqueeze(0), heads)
        raw_similarity = torch.einsum(
            "bhd,bnd->bhn", F.normalize(q, dim=-1), F.normalize(state.keys, dim=-1)
        ).mean(dim=1)
        baseline_predictions.append(int(raw_similarity.argmax(dim=-1).item()))
        _, weights, _, _ = bank.read(state, q, beta)
        mosaic_predictions.append(int(weights.mean(dim=1).argmax(dim=-1).item()))

    expected = torch.arange(n_items)
    baseline_accuracy = (torch.tensor(baseline_predictions) == expected).float().mean().item()
    mosaic_accuracy = (torch.tensor(mosaic_predictions) == expected).float().mean().item()
    return {
        "items": n_items,
        "dimension": dim,
        "query_noise_std": noise_std,
        "cosine_top1_accuracy": baseline_accuracy,
        "mosaic_topk_accuracy": mosaic_accuracy,
    }


def conflict_calibration_benchmark(dim: int = 32, heads: int = 4, seed: int = 321) -> dict:
    torch.manual_seed(seed)
    bank = AssociativeMemoryBank(
        slots=8,
        dim=dim,
        heads=heads,
        topk=4,
        match_threshold=0.85,
        value_match_threshold=0.25,
    )
    state = bank.initial_state(1, torch.device("cpu"), torch.float32)
    key = F.normalize(torch.randn(1, dim), dim=-1)
    value_a = torch.zeros(1, dim)
    value_b = torch.zeros(1, dim)
    value_a[0, 0] = 1.0
    value_b[0, 1] = 1.0
    q = repeated(key, heads)
    beta = torch.ones(heads) * 12.0

    state, _ = bank.write(state, q, repeated(value_a, heads), torch.ones(1))
    _, _, confidence_before, _ = bank.read(state, q, beta)
    state, _ = bank.write(state, q, repeated(value_b, heads), torch.ones(1))
    _, _, confidence_after, _ = bank.read(state, q, beta)
    return {
        "slots_after_conflicting_write": int(state.occupancy.sum().item()),
        "ambiguity_mass": float(state.ambiguity.sum().item()),
        "confidence_before_conflict": float(confidence_before.item()),
        "confidence_after_conflict": float(confidence_after.item()),
        "confidence_drop": float((confidence_before - confidence_after).item()),
    }


def multivalue_reuse_benchmark(dim: int = 32, heads: int = 4, seed: int = 456) -> dict:
    """Check that a repeated conflicting variant reuses its own trace."""
    torch.manual_seed(seed)
    bank = AssociativeMemoryBank(
        slots=8, dim=dim, heads=heads, topk=4,
        match_threshold=0.85, value_match_threshold=0.25,
    )
    state = bank.initial_state(1, torch.device("cpu"), torch.float32)
    key = F.normalize(torch.randn(1, dim), dim=-1)
    value_a = torch.zeros(1, dim)
    value_b = torch.zeros(1, dim)
    value_a[0, 0] = 1.0
    value_b[0, 1] = 1.0
    q = repeated(key, heads)
    gate = torch.ones(1)

    state, _ = bank.write(state, q, repeated(value_a, heads), gate)
    state, _ = bank.write(state, q, repeated(value_b, heads), gate)
    slots_after_split = int(state.occupancy.sum().item())
    precision_before = float(state.value_precision.sum().item())
    state, _ = bank.write(state, q, repeated(value_b, heads), gate)
    return {
        "slots_after_first_conflict": slots_after_split,
        "slots_after_repeating_existing_variant": int(state.occupancy.sum().item()),
        "value_precision_increased": float(state.value_precision.sum().item()) > precision_before,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=48)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--noise", type=float, default=0.08)
    args = parser.parse_args()

    result = {
        "benchmark_type": "mechanism_microbenchmark_not_trained_model_evaluation",
        "clean_retrieval": clean_retrieval_benchmark(
            n_items=args.items,
            dim=args.dim,
            heads=args.heads,
            noise_std=args.noise,
        ),
        "conflict_calibration": conflict_calibration_benchmark(
            dim=args.dim, heads=args.heads
        ),
        "multivalue_reuse": multivalue_reuse_benchmark(
            dim=args.dim, heads=args.heads
        ),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
