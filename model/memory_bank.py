from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

def topk_sparse_softmax(sim: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes Top-K sparse softmax.
    Values outside top-k are masked to -inf before softmax.
    Returns:
        weights: Softmax distribution over top-k slots [B, H, N]
        mask: Boolean mask indicating selected slots [B, H, N]
    """
    B, H, N = sim.shape
    sim_flat = sim.view(B * H, N)
    _, idx = torch.topk(sim_flat, k=min(k, N), dim=-1)
    mask = torch.zeros_like(sim_flat, dtype=torch.bool)
    arange = torch.arange(B * H, device=sim.device).unsqueeze(1)
    mask[arange, idx] = True
    mask = mask.view(B, H, N)
    masked_sim = sim.masked_fill(~mask, float('-inf'))
    weights = F.softmax(masked_sim, dim=-1)
    return weights, mask

class MemorySynthesizer(nn.Module):
    """
    Implements 'Imaginative Replay'.
    """
    def __init__(self, slot_dim: int, n_heads: int, n_layers: int, device: str):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=slot_dim, nhead=n_heads, dim_feedforward=slot_dim * 2,
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers).to(device)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        return self.transformer(memory)

class ContextWeightingNetwork(nn.Module):
    """
    Learns to assign importance weights to memory dimensions based on the query context.
    Input: Query Vector [B, H, D]
    Output: Feature Weights [B, H, D] (in range 0-2, centered at 1)
    """
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, dim),
            nn.Sigmoid()
        )
    
    def forward(self, query: torch.Tensor) -> torch.Tensor:
        return self.net(query) * 2.0

class ConfidenceHead(nn.Module):
    """
    Uncertainty-Aware Read
    Predicts confidence [0,1] from read keys.
    Low entropy of attention = high confidence.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, read_keys: torch.Tensor) -> torch.Tensor:
        # Average over heads -> [B, D]
        x = read_keys.mean(dim=1)
        return self.net(x).squeeze(-1)

class MultiHeadMemoryBank(nn.Module):
    def __init__(self, num_slots: int, slot_dim: int, n_heads: int = 8, topk: int = 16,
                 policy: str = "meta", use_decay_gate: bool = True, decay_rate: float = 0.99,
                 bottleneck_dim: int = 64, n_synthesis_layers: int = 2, synthesis_heads: int = 4,
                 use_hebbian_graph: bool = True, hebbian_lr: float = 0.05, 
                 hebbian_decay: float = 0.995, graph_influence: float = 0.3, cfg=None):
        super().__init__()
        
        self.cfg = cfg
        self.slot_dim = slot_dim
        self.n_heads = n_heads
        self.topk = topk
        self.policy = policy
        
        # Hebbian Graph & Topological parameters
        self.use_hebbian_graph = use_hebbian_graph
        self.hebbian_lr = hebbian_lr
        self.hebbian_decay = hebbian_decay
        self.graph_influence = graph_influence
        self.spreading_steps = cfg.memory.spreading_steps if cfg else 1

        # Context-Dependent Metric Learning
        self.use_context_metric = cfg.memory.use_context_metric if cfg else False
        if self.use_context_metric:
            self.context_weigher = ContextWeightingNetwork(slot_dim).to(cfg.device)

        # Semantic Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Linear(slot_dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, slot_dim)
        ).to(cfg.device)

        # Neural Synthesizer
        self.synthesizer = MemorySynthesizer(slot_dim, synthesis_heads, n_synthesis_layers, cfg.device)

        # Meta-Policy Gate
        if policy == "meta":
            self.meta_gate = nn.Linear(slot_dim, 3).to(cfg.device) 

        # Base init vector
        self.init_memory = nn.Parameter(torch.randn(1, 1, slot_dim, device=cfg.device) * 0.01)
        nn.init.orthogonal_(self.init_memory)

        # Decay mechanism
        self.use_decay_gate = use_decay_gate
        self.decay_rate = decay_rate
        if use_decay_gate:
            initial_decay = min(max(float(decay_rate), 1e-4), 1.0 - 1e-4)
            initial_logit = torch.logit(torch.tensor(initial_decay, device=cfg.device))
            self.decay_gate = nn.Parameter(initial_logit.reshape(1))
        
        # STM/LTM params
        self.stm_slots = cfg.memory.stm_slots
        self.ltm_slots = cfg.memory.ltm_slots
        self.stm_decay_rate = cfg.memory.stm_decay_rate
        self.ltm_decay_rate = cfg.memory.ltm_decay_rate
        
        # Curriculum Consolidation
        self.use_dynamic_consolidation = cfg.memory.use_dynamic_consolidation
        self.base_consolidation_threshold = cfg.memory.consolidation_threshold
        self.consolidation_percentile = cfg.memory.consolidation_percentile
        
        # Forgetting
        self.prune_threshold = cfg.memory.prune_threshold
        self.forget_rate_multiplier = cfg.memory.forget_rate_multiplier

        # Uncertainty-Aware Read
        self.use_uncertainty_aware_read = cfg.memory.use_uncertainty_aware_read
        if self.use_uncertainty_aware_read:
            self.confidence_head = ConfidenceHead(slot_dim).to(cfg.device)

        # Buffers
        self.register_buffer("stm_adjacency", torch.zeros(1, self.stm_slots, self.stm_slots, device=cfg.device))
        self.register_buffer("stm_prev_access_mean", torch.zeros(1, self.stm_slots, device=cfg.device))
        self.register_buffer("stm_age", torch.zeros(1, self.stm_slots, device=cfg.device))

        self.register_buffer("ltm_adjacency", torch.zeros(1, self.ltm_slots, self.ltm_slots, device=cfg.device))
        self.register_buffer("ltm_prev_access_mean", torch.zeros(1, self.ltm_slots, device=cfg.device))
        self.register_buffer("ltm_age", torch.zeros(1, self.ltm_slots, device=cfg.device))

        self.read_head_merge = nn.Linear(n_heads * slot_dim, slot_dim).to(cfg.device)
        self.read_norm = nn.LayerNorm(slot_dim).to(cfg.device)

    def reset_memory(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        self.stm_age = torch.zeros(batch_size, self.stm_slots, device=device)
        self.stm_adjacency = torch.zeros(batch_size, self.stm_slots, self.stm_slots, device=device)
        self.stm_prev_access_mean = torch.zeros(batch_size, self.stm_slots, device=device)
        stm_mem = self.init_memory.expand(batch_size, self.stm_slots, -1).clone().to(device)
        
        self.ltm_age = torch.zeros(batch_size, self.ltm_slots, device=device)
        self.ltm_adjacency = torch.zeros(batch_size, self.ltm_slots, self.ltm_slots, device=device)
        self.ltm_prev_access_mean = torch.zeros(batch_size, self.ltm_slots, device=device)
        ltm_mem = self.init_memory.expand(batch_size, self.ltm_slots, -1).clone().to(device)
        
        return stm_mem, ltm_mem

    def apply_decay(self, memory: torch.Tensor, decay_rate: float) -> torch.Tensor:
        if self.use_decay_gate:
            # Initialize the learnable gate to reproduce the configured
            # decay_rate (rather than sigmoid(0.99) ~= 0.73).
            decay = torch.sigmoid(self.decay_gate).view(1, 1, 1)
            memory = memory * decay
        else:
            memory = memory * decay_rate
        return memory

    def synthesize(self, memory: torch.Tensor) -> torch.Tensor:
        delta = self.synthesizer(memory)
        return F.normalize(memory + 0.1 * delta, dim=-1)

    def update_hebbian_graph(self, current_weights: torch.Tensor, adjacency: torch.Tensor, prev_access_mean: torch.Tensor):
        if not self.use_hebbian_graph:
            return adjacency, prev_access_mean
        with torch.no_grad():
            curr_act = current_weights.mean(dim=1)
            hebbian_update = torch.bmm(prev_access_mean.unsqueeze(2), curr_act.unsqueeze(1))
            adjacency = (adjacency * self.hebbian_decay) + (self.hebbian_lr * hebbian_update)
            adjacency = torch.clamp(adjacency, max=1.0)
            prev_access_mean = curr_act.detach()
        return adjacency, prev_access_mean

    def read(self, memory: torch.Tensor, adjacency: torch.Tensor, read_keys: torch.Tensor, beta: torch.Tensor, age: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. Context-Dependent Metric Learning
        if self.use_context_metric:
            feature_weights = self.context_weigher(read_keys)
            weighted_keys = read_keys * feature_weights
            weighted_memory = memory.unsqueeze(1) * feature_weights.unsqueeze(2)
            k_norm = F.normalize(weighted_keys, dim=-1)
            m_norm = F.normalize(weighted_memory, dim=-1)
            sim = torch.einsum('bhd,bhnd->bhn', k_norm, m_norm) * beta.unsqueeze(-1)
        else:
            k_norm = F.normalize(read_keys, dim=-1)
            m_norm = F.normalize(memory, dim=-1)
            sim = torch.einsum('bhd,bnd->bhn', k_norm, m_norm) * beta.unsqueeze(-1)

        # 2. Content Addressing
        w_content, _ = topk_sparse_softmax(sim, self.topk)

        # 3. Spreading Activation
        if self.use_hebbian_graph:
            w_current = w_content
            for _ in range(self.spreading_steps):
                spread_signal = torch.matmul(w_current, adjacency)
                w_current = w_current + (self.graph_influence * spread_signal)
            w_final = w_current / (w_current.sum(dim=-1, keepdim=True) + 1e-8)
        else:
            w_final = w_content

        # 4. Meta-Policy
        # Older slots are a useful replacement prior, but should not distort
        # content matching.  The prior is only an optional expert selected
        # by the learned gate.
        if self.policy == "meta":
            gate_logits = self.meta_gate(read_keys)
            gate_weights = F.softmax(gate_logits, dim=-1).unsqueeze(-1)
            w_uniform = torch.ones_like(w_final) / memory.size(1)
            # Deterministic third expert: age-prioritized retrieval.  Random
            # attention made evaluation stochastic and did not correspond to
            # a controllable memory operation.
            if age is None:
                w_age = w_uniform
            else:
                w_age = F.softmax(age.unsqueeze(1).expand(-1, self.n_heads, -1), dim=-1)
            w_stack = torch.stack([w_final, w_uniform, w_age], dim=2)
            final_weights = (w_stack * gate_weights).sum(dim=2)
        else:
            final_weights = w_final

        # 5. Retrieve
        read_per_head = torch.einsum('bhn,bnd->bhd', final_weights, memory)
        read_combined = self.read_norm(self.read_head_merge(read_per_head.reshape(read_per_head.shape[0], -1)))

        # Uncertainty-Aware Read
        confidence = torch.ones(read_combined.shape[0], device=read_combined.device)
        if self.use_uncertainty_aware_read:
            confidence = self.confidence_head(read_keys)

        return read_combined, final_weights, confidence

    def write(self, memory: torch.Tensor, adjacency: torch.Tensor, age: torch.Tensor, prev_access_mean: torch.Tensor,
              write_keys: torch.Tensor, write_vals: torch.Tensor, erase: torch.Tensor, add_gate: torch.Tensor, beta: torch.Tensor, decay_rate: float) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            new_age = age + 1.0

        compressed_vals = self.bottleneck(write_vals)
        
        if self.use_context_metric:
            feature_weights = self.context_weigher(write_keys)
            weighted_keys = write_keys * feature_weights
            weighted_memory = memory.unsqueeze(1) * feature_weights.unsqueeze(2)
            k_norm = F.normalize(weighted_keys, dim=-1)
            m_norm = F.normalize(weighted_memory, dim=-1)
            sim = torch.einsum('bhd,bhnd->bhn', k_norm, m_norm) * beta.unsqueeze(-1)
        else:
            k_norm = F.normalize(write_keys, dim=-1)
            m_norm = F.normalize(memory, dim=-1)
            sim = torch.einsum('bhd,bnd->bhn', k_norm, m_norm) * beta.unsqueeze(-1)

        age_bias = (age / (age.max() + 1e-8)).unsqueeze(1)
        sim = sim + age_bias

        weights, _ = topk_sparse_softmax(sim, self.topk)

        w_unsq = weights.unsqueeze(-1)
        erase_unsq = erase.unsqueeze(-1).unsqueeze(-1)
        add_unsq = add_gate.unsqueeze(-1).unsqueeze(-1) * compressed_vals.unsqueeze(2)

        mem_exp = memory.unsqueeze(1).expand(-1, self.n_heads, -1, -1)
        mem_after_erase = mem_exp * (1 - w_unsq * erase_unsq)
        
        new_memory = mem_after_erase + w_unsq * add_unsq
        new_memory = new_memory.mean(dim=1)
        new_memory = F.normalize(new_memory + 1e-8, dim=-1)
        new_memory = self.apply_decay(new_memory, decay_rate)

        with torch.no_grad():
            accessed = (weights.mean(dim=1) > 0.01).float()
            new_age = new_age * (1 - accessed)

        return new_memory, weights, new_age

    def consolidate(self, stm_memory, stm_weights, ltm_memory, ltm_adjacency):
        """
        Entropy utilization + top-percentile only.
        High entropy = poor utilization -> do NOT transfer.
        """
        with torch.no_grad():
            # Base utility
            stm_util = stm_weights.mean(dim=1).mean(dim=0)

            if self.cfg.memory.use_entropy_utilization:
                p = stm_weights.mean(dim=1) / (stm_weights.mean(dim=1).sum(-1, keepdim=True) + 1e-8)
                entropy = - (p * torch.log(p + 1e-8))  # (B, N_slots)
                N = stm_weights.shape[-1]
                entropy_factor = 1 - entropy.mean(dim=0) / torch.log(torch.tensor(N, device=stm_weights.device))
                utilization = stm_util * entropy_factor
            else:
                utilization = stm_util

            threshold = torch.quantile(utilization, self.consolidation_percentile)
            threshold = max(threshold, self.base_consolidation_threshold)
            candidate_mask = utilization > threshold
            if not candidate_mask.any():
                return stm_memory, ltm_memory, ltm_adjacency

            src_indices = torch.nonzero(candidate_mask).squeeze(1)
            if len(src_indices) > 16:
                _, top_k = torch.topk(utilization, k=16)
                src_indices = top_k

            ltm_age_mean = self.ltm_age.mean(dim=0)
            _, dst_indices = torch.topk(ltm_age_mean, k=len(src_indices))

            new_stm = stm_memory.clone()
            new_ltm = ltm_memory.clone()

            transferred_content = new_stm[:, src_indices, :]
            new_ltm[:, dst_indices, :] = transferred_content
            noise = torch.randn_like(transferred_content) * 0.01
            new_stm[:, src_indices, :] = noise

            self.stm_age[:, src_indices] = 0
            self.ltm_age[:, dst_indices] = 0

        return new_stm, new_ltm, ltm_adjacency

    def prune_weak_edges(self, adjacency: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            mask = adjacency > self.prune_threshold
            adjacency = adjacency * mask.float()
        return adjacency

    def active_forget(self, memory: torch.Tensor, forget_mask: torch.Tensor, decay_rate: float) -> torch.Tensor:
        enhanced_decay = decay_rate * (1.0 / self.forget_rate_multiplier)
        decay_tensor = torch.ones_like(forget_mask, dtype=memory.dtype, device=memory.device) * decay_rate
        decay_tensor[forget_mask.bool()] = enhanced_decay
        return memory * decay_tensor.unsqueeze(-1)
