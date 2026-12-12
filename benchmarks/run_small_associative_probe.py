"""Reproducible small end-to-end PPM learning probe.

This is an intentionally small synthetic MQAR-style experiment, not a
canonical MQAR benchmark and not a matched comparison against other memories.
It trains a compact Transformer+PPM model for a fixed number of updates and
reports accuracy over the complete deterministic validation split.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import cfg
from data.associative_recall import AssociativeRecallDataset
from model.memnet import MemNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=250)
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--architecture", choices=["predictive_bayes", "mosaic"],
        default="predictive_bayes",
    )
    parser.add_argument("--no-memory-nll", action="store_true")
    parser.add_argument(
        "--no-writes", action="store_true",
        help="Ablation: disable all memory writes while keeping the same model/controller",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.updates < 1 or args.batch_size < 1 or args.threads < 1:
        raise ValueError("updates, batch-size, and threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = torch.device(args.device)

    # Compact but nontrivial configuration for reproducible CPU verification.
    cfg.device = str(device)
    cfg.seed = args.seed
    cfg.model.vocab_size = 12
    cfg.model.embed_dim = 16
    cfg.model.hidden_dim = 32
    cfg.model.num_layers = 1
    cfg.model.num_heads_attn = 4
    cfg.model.max_seq_len = 64
    cfg.memory.architecture = args.architecture
    cfg.memory.dim = 8
    cfg.memory.heads = 2
    cfg.memory.feature_dim = 12
    cfg.memory.topk = 4
    cfg.memory.stm_slots = 16
    cfg.memory.ltm_slots = 32
    cfg.memory.consolidation_interval = 8
    cfg.memory.consolidation_topk = 2
    cfg.memory.lambda_memory_nll = (
        1e-3 if args.architecture == "predictive_bayes" and not args.no_memory_nll else 0.0
    )
    cfg.task.num_pairs = 3
    cfg.task.num_queries = 2
    cfg.task.delay_len = 4

    train_dataset = AssociativeRecallDataset(cfg, "train")
    validation_dataset = AssociativeRecallDataset(cfg, "val")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=args.batch_size, shuffle=False
    )

    model = MemNet(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    iterator = iter(train_loader)
    checkpoints: list[dict[str, float | int]] = []

    for update in range(1, args.updates + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        inputs, targets, write_mask, write_key_mask = (
            tensor.to(device, non_blocking=True) for tensor in batch
        )
        if args.no_writes:
            write_mask = torch.zeros_like(write_mask)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits, _, auxiliary = model(
            inputs,
            return_attn=cfg.memory.lambda_memory_nll > 0,
            write_mask=write_mask,
            write_key_mask=write_key_mask,
        )
        task_loss = loss_fn(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        objective = task_loss
        memory_nll_value = 0.0
        if cfg.memory.lambda_memory_nll > 0:
            memory_nll = auxiliary["innovation_nll"].sum() / (
                auxiliary["write_weight"].sum() * cfg.memory.dim + 1e-8
            )
            objective = task_loss + cfg.memory.lambda_memory_nll * memory_nll
            memory_nll_value = float(memory_nll.detach())
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()

        if update % 100 == 0 or update == args.updates:
            model.eval()
            total_queries = 0
            total_correct = 0
            validation_losses: list[float] = []
            with torch.no_grad():
                for batch in validation_loader:
                    x, y, write, key = (
                        tensor.to(device, non_blocking=True) for tensor in batch
                    )
                    if args.no_writes:
                        write = torch.zeros_like(write)
                    predictions, _, _ = model(
                        x, write_mask=write, write_key_mask=key
                    )
                    loss = loss_fn(
                        predictions.reshape(-1, predictions.shape[-1]), y.reshape(-1)
                    )
                    valid = y != -100
                    total_correct += (
                        predictions.argmax(dim=-1)[valid] == y[valid]
                    ).sum().item()
                    total_queries += valid.sum().item()
                    validation_losses.append(float(loss))

            record = {
                "update": update,
                "train_task_loss": float(task_loss.detach()),
                "train_objective_loss": float(objective.detach()),
                "memory_nll": memory_nll_value,
                "validation_loss": float(np.mean(validation_losses)),
                "validation_accuracy": total_correct / max(total_queries, 1),
                "validation_queries": total_queries,
            }
            checkpoints.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)

    print(json.dumps({
        "seed": args.seed,
        "architecture": args.architecture,
        "no_writes": args.no_writes,
        "records": checkpoints,
    }, indent=2))


if __name__ == "__main__":
    main()
