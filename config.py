from dataclasses import dataclass, field
import torch


@dataclass
class MemoryConfig:
    # Recursive Predictive-State Memory is the research default. MOSAIC and
    # Predictive Posterior Memory remain selectable comparison baselines.
    architecture: str = "rpsm"
    dim: int = 128
    heads: int = 8
    topk: int = 8
    stm_slots: int = 64
    ltm_slots: int = 256

    # Predictive Posterior Memory baseline. Its posterior is exact for the
    # learned-feature linear-Gaussian key/value model with a Normal-Inverse-
    # Gamma prior; feature_dim sets the memory-state rank.
    feature_dim: int = 64
    prior_variance: float = 1.0
    prior_shape: float = 2.5
    prior_predictive_variance: float = 1.0
    lambda_memory_nll: float = 1e-3

    # Recursive Predictive-State Memory (RPSM).
    rpsm_basis_slots: int = 64
    rpsm_residual_slots: int = 8
    rpsm_match_threshold: float = 0.90
    rpsm_value_match_threshold: float = 0.55
    rpsm_surprise_threshold: float = 0.75
    rpsm_age_penalty: float = 2.0
    rpsm_counterexample_threshold: float = 0.20
    rpsm_counterexample_expansion: bool = True

    # Associative matching and Bayesian-style online updates.
    match_threshold: float = 0.88
    value_match_threshold: float = 0.20
    base_write_precision: float = 2.0
    ambiguity_penalty: float = 0.35

    # Slow-memory consolidation.
    consolidation_interval: int = 16
    consolidation_topk: int = 4
    consolidation_min_importance: float = 0.002
    ltm_write_gate: float = 0.7

    # Kept for config-file compatibility with the first research prototype.
    # The MOSAIC path does not use these legacy mechanisms.
    slots: int = 128
    policy: str = "meta"
    decay_rate: float = 0.99
    use_decay_gate: bool = True
    age_decay: float = 0.995
    bottleneck_dim: int = 64
    n_synthesis_layers: int = 2
    synthesis_heads: int = 4
    synthesis_interval: int = 4
    use_hebbian_graph: bool = True
    hebbian_lr: float = 0.05
    hebbian_decay: float = 0.995
    spreading_steps: int = 2
    graph_influence: float = 0.3
    stm_decay_rate: float = 0.95
    ltm_decay_rate: float = 0.995
    use_dynamic_consolidation: bool = True
    consolidation_threshold: float = 0.1
    consolidation_percentile: float = 0.85
    prune_threshold: float = 0.1
    forget_rate_multiplier: float = 2.0
    use_context_metric: bool = True
    use_uncertainty_aware_read: bool = True
    uncertainty_alpha: float = 0.7
    entropy_temperature: float = 0.1
    use_entropy_utilization: bool = True
    min_entropy_threshold: float = 0.5


@dataclass
class ModelConfig:
    vocab_size: int = 20
    embed_dim: int = 128
    hidden_dim: int = 512
    num_layers: int = 2
    num_heads_attn: int = 8
    max_seq_len: int = 2048


@dataclass
class TaskConfig:
    seq_len: int = 10
    delay_len: int = 100
    num_pairs: int = 5
    num_queries: int = 5
    num_classes: int = 5


@dataclass
class TrainConfig:
    batch_size: int = 16
    lr: float = 2e-4
    epochs: int = 20
    grad_clip: float = 1.0
    lambda_sparsity: float = 0.0
    lambda_diversity: float = 0.0
    lambda_utilization: float = 0.0
    lambda_hallucination: float = 0.0
    lambda_graph_sparsity: float = 0.0
    lambda_uncertainty: float = 0.0
    lambda_closure: float = 0.10
    lambda_basis_rate: float = 0.005
    patience: int = 5
    use_wandb: bool = False
    mixed_precision: bool = False
    use_compile: bool = False
    ddp: bool = False
    world_size: int = 1
    num_workers: int = 0
    log_interval: int = 50
    save_path: str = "checkpoints/rpsm_memnet.pt"


@dataclass
class BaseConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


cfg = BaseConfig()
