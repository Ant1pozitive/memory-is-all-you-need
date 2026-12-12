"""Train RPSM (or a selectable PPM/MOSAIC baseline) on synthetic memory tasks."""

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
from data.branching_predictive import BranchingPredictiveDataset
from data.counterfactual_branching import CounterfactualBranchingDataset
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
        "branching": BranchingPredictiveDataset,
        "counterfactual": CounterfactualBranchingDataset,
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


def unpack_counterfactual_batch(batch, device: torch.device):
    if len(batch) != 11:
        raise ValueError("counterfactual batches must contain 11 tensors")
    return tuple(value.to(device, non_blocking=True) for value in batch)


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
    model_config = getattr(model, "cfg", cfg)
    memory_config = model_config.memory
    train_config = model_config.train
    architecture = getattr(model, "architecture", memory_config.architecture)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    total_task_loss = 0.0
    total_objective_loss = 0.0
    total_memory_nll = 0.0
    total_closure_loss = 0.0
    total_basis_rate = 0.0
    memory_nll_batches = 0
    closure_batches = 0
    basis_rate_batches = 0
    total_correct = 0
    total_tokens = 0
    steps = 0

    use_memory_nll = (
        architecture == "predictive_bayes" and memory_config.lambda_memory_nll > 0.0
    )
    use_closure = architecture == "rpsm" and train_config.lambda_closure > 0.0
    needs_auxiliary = use_memory_nll or use_closure or architecture == "rpsm"

    iterator = tqdm(loader, desc=label, leave=False)
    grad_context = torch.enable_grad if training else torch.no_grad
    for batch in iterator:
        counterfactual = len(batch) == 11
        if counterfactual:
            if architecture != "rpsm":
                raise ValueError("paired counterfactual training requires --architecture rpsm")
            (
                prefix, prefix_write_mask, prefix_write_key_mask,
                branch_a, target_a, write_a, key_a,
                branch_b, target_b, write_b, key_b,
            ) = unpack_counterfactual_batch(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
        else:
            inputs, targets, write_mask, write_key_mask = unpack_batch(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)

        with grad_context():
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=amp_enabled,
            ):
                if counterfactual:
                    paired = model.forward_counterfactual_branches(
                        prefix=prefix,
                        branch_a=branch_a,
                        branch_b=branch_b,
                        prefix_write_mask=prefix_write_mask,
                        prefix_write_key_mask=prefix_write_key_mask,
                        branch_a_write_mask=write_a,
                        branch_a_write_key_mask=key_a,
                        branch_b_write_mask=write_b,
                        branch_b_write_key_mask=key_b,
                        target_a=target_a,
                        target_b=target_b,
                        compute_closure=use_closure,
                    )
                    logits_a = paired["logits_a"]
                    logits_b = paired["logits_b"]
                    aux_a = paired["auxiliary_a"]
                    aux_b = paired["auxiliary_b"]
                    task_loss_a = loss_fn(
                        logits_a.reshape(-1, logits_a.shape[-1]), target_a.reshape(-1)
                    )
                    task_loss_b = loss_fn(
                        logits_b.reshape(-1, logits_b.shape[-1]), target_b.reshape(-1)
                    )
                    task_loss = 0.5 * (task_loss_a + task_loss_b)
                    objective_loss = task_loss
                    memory_nll = task_loss.new_zeros(())
                    closure_loss = 0.5 * (
                        aux_a.get("closure_loss", task_loss.new_zeros(()))
                        + aux_b.get("closure_loss", task_loss.new_zeros(()))
                    )
                    basis_rate_loss = 0.5 * (
                        aux_a.get("basis_rate_loss", task_loss.new_zeros(()))
                        + aux_b.get("basis_rate_loss", task_loss.new_zeros(()))
                    )
                    if training:
                        objective_loss = (
                            objective_loss
                            + train_config.lambda_closure * closure_loss
                            + train_config.lambda_basis_rate * basis_rate_loss
                        )
                else:
                    logits, _, auxiliary = model(
                        inputs,
                        return_attn=needs_auxiliary,
                        write_mask=write_mask,
                        write_key_mask=write_key_mask,
                        compute_closure=use_closure,
                        closure_mask=(targets != -100) if use_closure else None,
                    )
                    task_loss = loss_fn(
                        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
                    )
                    objective_loss = task_loss
                    memory_nll = task_loss.new_zeros(())
                    closure_loss = task_loss.new_zeros(())
                    basis_rate_loss = task_loss.new_zeros(())

                    if use_memory_nll:
                        weighted_nll = auxiliary["innovation_nll"].sum()
                        effective_observations = auxiliary["write_weight"].sum()
                        memory_nll = weighted_nll / (
                            effective_observations * memory_config.dim + 1e-8
                        )
                        if training:
                            objective_loss = (
                                objective_loss
                                + memory_config.lambda_memory_nll * memory_nll
                            )

                    if use_closure:
                        closure_loss = auxiliary["closure_loss"]
                        basis_rate_loss = auxiliary["basis_rate_loss"]
                        if training:
                            objective_loss = (
                                objective_loss
                                + train_config.lambda_closure * closure_loss
                                + train_config.lambda_basis_rate * basis_rate_loss
                            )

            if training:
                scaler.scale(objective_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
                scaler.step(optimizer)
                scaler.update()

        if use_memory_nll:
            total_memory_nll += float(memory_nll.detach())
            memory_nll_batches += 1
        if use_closure:
            total_closure_loss += float(closure_loss.detach())
            total_basis_rate += float(basis_rate_loss.detach())
            closure_batches += 1
            basis_rate_batches += 1

        with torch.no_grad():
            if counterfactual:
                for branch_logits, branch_targets in (
                    (logits_a, target_a), (logits_b, target_b)
                ):
                    valid = branch_targets != -100
                    predictions = branch_logits.argmax(dim=-1)
                    total_correct += (predictions[valid] == branch_targets[valid]).sum().item()
                    total_tokens += valid.sum().item()
            else:
                valid = targets != -100
                predictions = logits.argmax(dim=-1)
                total_correct += (predictions[valid] == targets[valid]).sum().item()
                total_tokens += valid.sum().item()
            total_task_loss += float(task_loss.detach())
            total_objective_loss += float(objective_loss.detach())
        steps += 1
        iterator.set_postfix(loss=f"{float(task_loss.detach()):.4f}")
        if max_steps is not None and steps >= max_steps:
            break

    if steps == 0:
        raise RuntimeError("DataLoader produced no batches")
    return {
        "loss": total_task_loss / steps,
        "objective_loss": total_objective_loss / steps,
        "memory_nll": total_memory_nll / max(memory_nll_batches, 1),
        "closure_loss": total_closure_loss / max(closure_batches, 1),
        "basis_rate": total_basis_rate / max(basis_rate_batches, 1),
        "accuracy": total_correct / max(total_tokens, 1),
        "tokens": total_tokens,
        "steps": steps,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the memory-augmented Transformer (RPSM default; PPM/MOSAIC baselines)")
    parser.add_argument("--task", choices=["copy", "associative", "branching", "counterfactual", "omniglot"], default="counterfactual")
    parser.add_argument("--architecture", choices=["rpsm", "predictive_bayes", "mosaic"], default=cfg.memory.architecture)
    parser.add_argument("--epochs", type=int, default=cfg.train.epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.train.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.train.lr)
    parser.add_argument("--memory-nll-weight", type=float, default=cfg.memory.lambda_memory_nll,
                        help="Weight of the exact prequential Student-t key/value memory NLL")
    parser.add_argument("--memory-feature-dim", type=int, default=cfg.memory.feature_dim,
                        help="Feature rank for predictive_bayes memory")
    parser.add_argument("--closure-weight", type=float, default=cfg.train.lambda_closure,
                        help="Weight of causal full-context predictive-closure distillation")
    parser.add_argument("--basis-rate-weight", type=float, default=cfg.train.lambda_basis_rate,
                        help="Penalty on the fraction of active RPSM basis slots")
    parser.add_argument("--basis-slots", type=int, default=cfg.memory.rpsm_basis_slots)
    parser.add_argument("--residual-slots", type=int, default=cfg.memory.rpsm_residual_slots)
    parser.add_argument(
        "--counterexample-threshold", type=float,
        default=cfg.memory.rpsm_counterexample_threshold,
        help="Minimum teacher/student KL required to trigger basis refinement",
    )
    parser.add_argument("--disable-counterexample-expansion", action="store_true")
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
    if args.memory_nll_weight < 0 or args.memory_feature_dim < 1:
        raise ValueError("memory NLL weight must be non-negative and feature dim positive")
    if args.closure_weight < 0 or args.basis_rate_weight < 0:
        raise ValueError("closure and basis-rate weights must be non-negative")
    if args.basis_slots < 1 or args.residual_slots < 0:
        raise ValueError("basis slots must be positive and residual slots non-negative")
    if args.counterexample_threshold < 0:
        raise ValueError("counterexample threshold must be non-negative")
    if args.task == "counterfactual" and args.architecture != "rpsm":
        raise ValueError("the paired counterfactual task currently requires --architecture rpsm")
    if args.steps_per_epoch is not None and args.steps_per_epoch < 1:
        raise ValueError("steps-per-epoch must be positive")

    cfg.seed = args.seed
    cfg.task.delay_len = args.delay_len
    cfg.task.num_pairs = args.num_pairs
    cfg.task.num_queries = args.num_queries
    cfg.train.batch_size = args.batch_size
    cfg.train.lr = args.lr
    cfg.train.epochs = args.epochs
    cfg.memory.architecture = args.architecture
    cfg.train.lambda_closure = args.closure_weight
    cfg.train.lambda_basis_rate = args.basis_rate_weight
    cfg.memory.rpsm_basis_slots = args.basis_slots
    cfg.memory.rpsm_residual_slots = args.residual_slots
    cfg.memory.rpsm_counterexample_threshold = args.counterexample_threshold
    cfg.memory.rpsm_counterexample_expansion = not args.disable_counterexample_expansion
    cfg.memory.lambda_memory_nll = args.memory_nll_weight
    cfg.memory.feature_dim = args.memory_feature_dim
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
            f"train loss={train_metrics['loss']:.4f} "
            f"objective={train_metrics['objective_loss']:.4f} "
            f"closure={train_metrics['closure_loss']:.4f} "
            f"acc={train_metrics['accuracy']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} "
            f"val closure={val_metrics['closure_loss']:.4f} "
            f"acc={val_metrics['accuracy']:.4f}"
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
                            "memory_architecture": cfg.memory.architecture,
                            "closure_weight": cfg.train.lambda_closure,
                            "basis_rate_weight": cfg.train.lambda_basis_rate,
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
