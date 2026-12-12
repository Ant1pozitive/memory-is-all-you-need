"""Paired PPM-vs-MOSAIC experiment on the compact associative-recall task.

The Transformer controller and prediction head start from identical weights;
training batches and optimizer settings are identical. Memory modules retain
architecture-specific parameters and costs, so this is not a matched-FLOP
benchmark. The task is a small MQAR-style proxy, not canonical MQAR.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys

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


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=250)
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    return parser.parse_args()


def configure(seed: int, device: torch.device) -> None:
    cfg.device = str(device)
    cfg.seed = seed
    cfg.model.vocab_size = 12
    cfg.model.embed_dim = 16
    cfg.model.hidden_dim = 32
    cfg.model.num_layers = 1
    cfg.model.num_heads_attn = 4
    cfg.model.max_seq_len = 64
    cfg.memory.dim = 8
    cfg.memory.heads = 2
    cfg.memory.feature_dim = 12
    cfg.memory.topk = 4
    cfg.memory.stm_slots = 16
    cfg.memory.ltm_slots = 32
    cfg.memory.consolidation_interval = 8
    cfg.memory.consolidation_topk = 2
    cfg.memory.lambda_memory_nll = 1e-3
    cfg.task.num_pairs = 3
    cfg.task.num_queries = 2
    cfg.task.delay_len = 4


def create_batches(dataset, batch_size: int, updates: int, seed: int):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed),
    )
    batches = []
    iterator = iter(loader)
    for _ in range(updates):
        try:
            batches.append(next(iterator))
        except StopIteration:
            iterator = iter(loader)
            batches.append(next(iterator))
    return batches


def train_one(model, architecture: str, batches, device: torch.device, seed: int) -> None:
    # Reset stochastic layers so both controllers see the same dropout RNG stream.
    set_seed(seed + 10_000)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    for batch in batches:
        x, y, write_mask, key_mask = (
            tensor.to(device, non_blocking=True) for tensor in batch
        )
        optimizer.zero_grad(set_to_none=True)
        use_aux = architecture == "predictive_bayes" and cfg.memory.lambda_memory_nll > 0
        logits, _, auxiliary = model(
            x, return_attn=use_aux, write_mask=write_mask, write_key_mask=key_mask
        )
        task_loss = criterion(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        objective = task_loss
        if use_aux:
            nll = auxiliary["innovation_nll"].sum() / (
                auxiliary["write_weight"].sum() * cfg.memory.dim + 1e-8
            )
            objective = task_loss + cfg.memory.lambda_memory_nll * nll
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()


def evaluate(model, loader, device: torch.device) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    total_queries = 0
    total_correct = 0
    losses = []
    with torch.no_grad():
        for batch in loader:
            x, y, write_mask, key_mask = (
                tensor.to(device, non_blocking=True) for tensor in batch
            )
            logits, _, _ = model(x, write_mask=write_mask, write_key_mask=key_mask)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            valid = y != -100
            total_correct += (logits.argmax(dim=-1)[valid] == y[valid]).sum().item()
            total_queries += valid.sum().item()
            losses.append(float(loss))
    return {
        "validation_accuracy": total_correct / max(total_queries, 1),
        "validation_loss": float(np.mean(losses)),
        "validation_queries": total_queries,
    }


def main() -> None:
    args = arguments()
    if args.updates < 1 or args.batch_size < 1 or args.threads < 1:
        raise ValueError("updates, batch-size, and threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    configure(args.seed, device)

    train_dataset = AssociativeRecallDataset(cfg, "train")
    validation_dataset = AssociativeRecallDataset(cfg, "val")
    batches = create_batches(train_dataset, args.batch_size, args.updates, args.seed)
    validation_loader = DataLoader(
        validation_dataset, batch_size=args.batch_size, shuffle=False
    )

    # Capture one controller initialisation, then install it into both models.
    cfg.memory.architecture = "predictive_bayes"
    set_seed(args.seed)
    ppm = MemNet(cfg).to(device)
    controller_init = {
        key: value.detach().clone()
        for key, value in ppm.controller.state_dict().items()
    }
    prediction_head_init = {
        key: value.detach().clone()
        for key, value in ppm.hallucination_head.state_dict().items()
    }

    cfg.memory.architecture = "mosaic"
    set_seed(args.seed + 1)
    mosaic = MemNet(cfg).to(device)
    mosaic.controller.load_state_dict(controller_init)
    mosaic.hallucination_head.load_state_dict(prediction_head_init)

    ppm_result = {
        "architecture": "predictive_bayes",
        "parameter_count": sum(p.numel() for p in ppm.parameters()),
    }
    train_one(ppm, "predictive_bayes", batches, device, args.seed)
    ppm_result.update(evaluate(ppm, validation_loader, device))

    mosaic_result = {
        "architecture": "mosaic",
        "parameter_count": sum(p.numel() for p in mosaic.parameters()),
    }
    train_one(mosaic, "mosaic", batches, device, args.seed)
    mosaic_result.update(evaluate(mosaic, validation_loader, device))

    print(json.dumps({
        "seed": args.seed,
        "updates": args.updates,
        "batch_size": args.batch_size,
        "controller_initialisation_identical": True,
        "training_batches_identical": True,
        "matched_flops": False,
        "task": {
            "num_pairs": cfg.task.num_pairs,
            "num_queries": cfg.task.num_queries,
            "delay_len": cfg.task.delay_len,
            "vocab_size": cfg.model.vocab_size,
        },
        "results": [ppm_result, mosaic_result],
    }, indent=2))


if __name__ == "__main__":
    main()
