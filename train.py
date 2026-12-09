"""Train MOSAIC-MemNet on the repository's synthetic memory tasks."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import cfg
from data.associative_recall import AssociativeRecallDataset
from data.copy_dataset import CopyDataset
from data.omniglot_dataset import OmniglotDataset
from model.memnet import MemNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_dataset(task: str, config, split: str = "train"):
    datasets = {
        "copy": CopyDataset,
        "associative": AssociativeRecallDataset,
        "omniglot": OmniglotDataset,
    }
    try:
        return datasets[task](config, split)
    except KeyError as exc:
        raise ValueError(f"Unknown task: {task}") from exc


def unpack_batch(batch, device: torch.device):
    if len(batch) != 4:
        raise ValueError("dataset batches must contain input, target, write_mask, write_key_mask")
    inputs, targets, write_mask, write_key_mask = batch
    return (
        inputs.to(device, non_blocking=True),
        targets.to(device, non_blocking=True),
        write_mask.to(device, non_blocking=True),
        write_key_mask.to(device, non_blocking=True),
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    max_steps: int | None = None,
    label: str = "train",
):
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    steps = 0

    iterator = tqdm(loader, desc=label, leave=False)
    grad_context = torch.enable_grad if training else torch.no_grad
    for batch in iterator:
        inputs, targets, write_mask, write_key_mask = unpack_batch(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with grad_context():
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=amp_enabled,
            ):
                logits, _, _ = model(
                    inputs,
                    write_mask=write_mask,
                    write_key_mask=write_key_mask,
                )
                loss = loss_fn(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                scaler.step(optimizer)
                scaler.update()

        with torch.no_grad():
            valid = targets != -100
            predictions = logits.argmax(dim=-1)
            total_correct += (predictions[valid] == targets[valid]).sum().item()
            total_tokens += valid.sum().item()
            total_loss += float(loss.detach())
        steps += 1
        iterator.set_postfix(loss=f"{float(loss.detach()):.4f}")
        if max_steps is not None and steps >= max_steps:
            break

    if steps == 0:
        raise RuntimeError("DataLoader produced no batches")
    return {
        "loss": total_loss / steps,
        "accuracy": total_correct / max(total_tokens, 1),
        "tokens": total_tokens,
        "steps": steps,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the MOSAIC memory-augmented Transformer")
    parser.add_argument("--task", choices=["copy", "associative", "omniglot"], default="associative")
    parser.add_argument("--epochs", type=int, default=cfg.train.epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.train.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.train.lr)
    parser.add_argument("--delay-len", type=int, default=cfg.task.delay_len)
    parser.add_argument("--num-pairs", type=int, default=cfg.task.num_pairs,
                        help="Number of key/value pairs in associative/Omniglot tasks")
    parser.add_argument("--num-queries", type=int, default=cfg.task.num_queries,
                        help="Number of queries per associative-recall sequence")
    parser.add_argument("--steps-per-epoch", type=int, default=None,
                        help="Optional cap for quick smoke tests")
    parser.add_argument("--num-workers", type=int, default=cfg.train.num_workers)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--amp", action="store_true", help="Enable CUDA mixed precision")
    parser.add_argument("--output", type=str, default=cfg.train.save_path)
    parser.add_argument("--no-save", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.delay_len < 0:
        raise ValueError("epochs/batch-size must be positive and delay-len non-negative")
    if args.num_pairs < 1 or args.num_queries < 1:
        raise ValueError("num-pairs and num-queries must be positive")
    if args.steps_per_epoch is not None and args.steps_per_epoch < 1:
        raise ValueError("steps-per-epoch must be positive")

    cfg.seed = args.seed
    cfg.task.delay_len = args.delay_len
    cfg.task.num_pairs = args.num_pairs
    cfg.task.num_queries = args.num_queries
    cfg.train.batch_size = args.batch_size
    cfg.train.lr = args.lr
    cfg.train.epochs = args.epochs
    cfg.train.num_workers = args.num_workers
    set_seed(args.seed)

    device = torch.device(cfg.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    train_dataset = get_dataset(args.task, cfg, "train")
    val_dataset = get_dataset(args.task, cfg, "val")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = MemNet(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_accuracy = -1.0
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, optimizer, scaler, device, amp_enabled,
            max_steps=args.steps_per_epoch, label=f"epoch {epoch} train",
        )
        val_metrics = run_epoch(
            model, val_loader, None, scaler, device, amp_enabled,
            max_steps=args.steps_per_epoch, label=f"epoch {epoch} validation",
        )
        print(
            f"Epoch {epoch:03d} | "
            f"train loss={train_metrics['loss']:.4f} acc={train_metrics['accuracy']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} acc={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            if not args.no_save:
                output = Path(args.output)
                output.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": {
                            "task": args.task,
                            "seed": args.seed,
                            "delay_len": args.delay_len,
                            "num_pairs": args.num_pairs,
                            "num_queries": args.num_queries,
                            "vocab_size": cfg.model.vocab_size,
                            "memory": vars(cfg.memory),
                            "model": vars(cfg.model),
                        },
                        "best_val_accuracy": best_accuracy,
                    },
                    output,
                )
    print(f"Best validation accuracy: {best_accuracy:.4f}")
    if not args.no_save:
        print(f"Checkpoint: {args.output}")


if __name__ == "__main__":
    main()
