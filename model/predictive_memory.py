"""Predictive Posterior Memory (PPM).

PPM is an online Bayesian linear associative memory.  A learned feature map
phi(k) turns each key into a fixed-dimensional feature vector.  For each head
and output coordinate, PPM maintains the exact Normal-Inverse-Gamma posterior
for the linear-Gaussian model

    y | w, sigma^2, phi ~ Normal(phi.T @ w, sigma^2)
    w | sigma^2       ~ Normal(0, sigma^2 * V0)
    sigma^2           ~ InvGamma(a0, b0).

The state (V_n, m_n, a_n, b_n) is a sufficient statistic for all writes under
this model.  It is updated with rank-one recursive least squares; no slot
matching, eviction, pairwise interaction enumeration, or heuristic confidence
score is required.

The posterior is exact conditional on the learned feature map and the stated
linear-Gaussian assumptions.  It is not a universal exact model of arbitrary
nonlinear key/value relations; the feature map controls approximation error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PredictiveMemoryState:
    covariance: torch.Tensor       # [B, H, F, F], posterior covariance factor V_n
    mean: torch.Tensor             # [B, H, F, D], posterior mean of linear weights
    shape: torch.Tensor            # [B, H], inverse-gamma shape a_n
    scale: torch.Tensor            # [B, H, D], inverse-gamma scale b_n
    observations: torch.Tensor     # [B, H], effective observation mass
    last_read: torch.Tensor        # [B, D]
    last_log_variance: torch.Tensor  # [B], log mean predictive variance
    pending_key: torch.Tensor      # [B, H, D]
    pending_key_valid: torch.Tensor  # [B], bool
    steps: int = 0

    def detach(self) -> "PredictiveMemoryState":
        return PredictiveMemoryState(**{
            name: getattr(self, name).detach()
            for name in self.__dataclass_fields__
            if name != "steps"
        }, steps=self.steps)


class PredictivePosteriorMemory(nn.Module):
    """Fixed-state Bayesian associative memory with exact NIG/RLS updates."""

    def __init__(
        self,
        dim: int,
        heads: int,
        feature_dim: int = 64,
        prior_variance: float = 1.0,
        prior_shape: float = 2.5,
        prior_predictive_variance: float = 1.0,
    ) -> None:
        super().__init__()
        if min(dim, heads, feature_dim) < 1:
            raise ValueError("dim, heads, and feature_dim must be positive")
        if prior_variance <= 0 or prior_shape <= 1 or prior_predictive_variance <= 0:
            raise ValueError("Bayesian prior variances must be positive and prior_shape > 1")
        self.dim = int(dim)
        self.heads = int(heads)
        self.feature_dim = int(feature_dim)
        self.prior_variance = float(prior_variance)
        self.prior_shape = float(prior_shape)
        self.prior_predictive_variance = float(prior_predictive_variance)
        # For a unit-norm feature, prior predictive variance is
        # b0/(a0-1) * (1 + prior_variance). Choose b0 accordingly.
        self.prior_scale = (
            prior_predictive_variance
            * (prior_shape - 1.0)
            / (1.0 + prior_variance)
        )

        self.feature_encoder = nn.Sequential(
            nn.Linear(dim, 2 * feature_dim),
            nn.GELU(),
            nn.Linear(2 * feature_dim, feature_dim),
        )
        self.feature_norm = nn.LayerNorm(feature_dim)
        # A linear map preserves posterior means. Predictive marginal variances
        # are propagated through its squared weights below.
        self.head_merge = nn.Linear(heads * dim, dim, bias=False)

    def encode(self, keys: torch.Tensor) -> torch.Tensor:
        """Map [B,H,D] keys to unit-norm [B,H,F] features."""
        if keys.ndim != 3 or keys.shape[1:] != (self.heads, self.dim):
            raise ValueError(
                f"keys must have shape [B,{self.heads},{self.dim}], got {tuple(keys.shape)}"
            )
        encoded = self.feature_norm(self.feature_encoder(keys))
        return F.normalize(encoded.float(), dim=-1, eps=1e-8)

    def initial_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> PredictiveMemoryState:
        # Bayesian sufficient statistics are intentionally accumulated in FP32,
        # even when the Transformer controller uses autocast.
        del dtype
        device = torch.device(device)
        b, h, f, d = batch_size, self.heads, self.feature_dim, self.dim
        covariance = torch.eye(f, device=device, dtype=torch.float32)
        covariance = covariance.view(1, 1, f, f).expand(b, h, -1, -1).clone()
        covariance = covariance * self.prior_variance
        shape = torch.full((b, h), self.prior_shape, device=device, dtype=torch.float32)
        scale = torch.full((b, h, d), self.prior_scale, device=device, dtype=torch.float32)
        # Match the recurrent signal to the actual initial output covariance.
        # Every head/output coordinate starts with the requested marginal prior
        # predictive variance; the linear head merge propagates it by A^2.
        head_variance = torch.full(
            (b, h * d), self.prior_predictive_variance,
            device=device, dtype=torch.float32,
        )
        output_variance = head_variance @ self.head_merge.weight.float().square().T
        initial_log_variance = output_variance.mean(dim=-1).clamp_min(1e-8).log()
        return PredictiveMemoryState(
            covariance=covariance,
            mean=torch.zeros((b, h, f, d), device=device, dtype=torch.float32),
            shape=shape,
            scale=scale,
            observations=torch.zeros((b, h), device=device, dtype=torch.float32),
            last_read=torch.zeros((b, d), device=device, dtype=torch.float32),
            last_log_variance=initial_log_variance,
            pending_key=torch.zeros((b, h, d), device=device, dtype=torch.float32),
            pending_key_valid=torch.zeros((b,), device=device, dtype=torch.bool),
            steps=0,
        )

    @staticmethod
    def nig_rls_update(
        covariance: torch.Tensor,
        mean: torch.Tensor,
        shape: torch.Tensor,
        scale: torch.Tensor,
        features: torch.Tensor,
        targets: torch.Tensor,
        weight: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One conjugate NIG/RLS update (unit weight is an ordinary observation).

        Shapes: covariance [B,H,F,F], mean [B,H,F,D], shape [B,H],
        scale [B,H,D], features [B,H,F], targets [B,H,D], weight [B,H].
        For 0 <= w <= 1, this implements a power-likelihood update in which
        the observation likelihood is raised to w. The public ``write`` method
        uses only binary commit masks, so its updates are ordinary exact
        Bayesian observations. w=0 is an exact no-op.
        Returns updated posterior and pre-update leverage.
        """
        phi = features.float()
        y = targets.float()
        w = weight.float().clamp(0.0, 1.0)
        p_phi = torch.einsum("bhfg,bhg->bhf", covariance, phi)
        leverage = torch.einsum("bhf,bhf->bh", phi, p_phi).clamp_min(0.0)
        denom = 1.0 + w * leverage
        gain = (w / denom).unsqueeze(-1) * p_phi
        prediction = torch.einsum("bhfd,bhf->bhd", mean, phi)
        residual = y - prediction

        mean_new = mean + gain.unsqueeze(-1) * residual.unsqueeze(-2)
        covariance_new = covariance - (
            (w / denom).view(*w.shape, 1, 1)
            * p_phi.unsqueeze(-1)
            * p_phi.unsqueeze(-2)
        )
        # Roundoff can introduce a tiny antisymmetric component. Symmetrization
        # preserves the exact update while improving finite-precision stability.
        covariance_new = 0.5 * (covariance_new + covariance_new.transpose(-1, -2))
        shape_new = shape + 0.5 * w
        scale_new = scale + 0.5 * (w / denom).unsqueeze(-1) * residual.square()
        return covariance_new, mean_new, shape_new, scale_new, leverage

    def read(
        self, state: PredictiveMemoryState, query_keys: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, PredictiveMemoryState, Dict[str, torch.Tensor]]:
        phi = self.encode(query_keys)
        posterior_mean = torch.einsum("bhfd,bhf->bhd", state.mean, phi)
        leverage = torch.einsum(
            "bhf,bhfg,bhg->bh", phi, state.covariance, phi
        ).clamp_min(0.0)
        # Variance of the exact Student-t posterior predictive distribution.
        # The model is defined only for shape > 1, so the variance exists.
        predictive_scale_squared = (
            state.scale / state.shape.unsqueeze(-1).clamp_min(1e-6)
        ) * (1.0 + leverage.unsqueeze(-1))
        variance = (
            state.scale / (state.shape.unsqueeze(-1) - 1.0).clamp_min(1e-6)
        ) * (1.0 + leverage.unsqueeze(-1))
        variance = variance.clamp_min(1e-8)
        predictive_scale_squared = predictive_scale_squared.clamp_min(1e-8)
        flat_mean = posterior_mean.reshape(query_keys.shape[0], -1)
        mean_read = self.head_merge(flat_mean)
        # For a linear transform A, diag(A diag(v) A^T) = (A^2) v.
        # This propagates the exact marginal posterior variances through the
        # head merge instead of attaching an unrelated confidence heuristic.
        output_variance = variance.reshape(query_keys.shape[0], -1) @ (
            self.head_merge.weight.square().T
        )
        has_observations = state.observations.sum(dim=-1) > 0
        mean_read = torch.where(
            has_observations.unsqueeze(-1), mean_read, torch.zeros_like(mean_read)
        )
        scalar_variance = output_variance.mean(dim=-1).clamp_min(1e-8)
        log_variance = scalar_variance.log()
        new_state = PredictiveMemoryState(
            covariance=state.covariance,
            mean=state.mean,
            shape=state.shape,
            scale=state.scale,
            observations=state.observations,
            last_read=mean_read,
            last_log_variance=log_variance,
            pending_key=state.pending_key,
            pending_key_valid=state.pending_key_valid,
            steps=state.steps,
        )
        diagnostics = {
            "features": phi,
            "posterior_leverage": leverage,
            "predictive_variance": variance,
            "predictive_scale_squared": predictive_scale_squared,
            "predictive_degrees_of_freedom": 2.0 * state.shape,
            "projected_predictive_variance": output_variance,
            "predictive_mean_per_head": posterior_mean,
        }
        return mean_read, log_variance, new_state, diagnostics

    def write(
        self,
        state: PredictiveMemoryState,
        write_keys: torch.Tensor,
        write_values: torch.Tensor,
        write_mask: torch.Tensor | None = None,
    ) -> Tuple[PredictiveMemoryState, Dict[str, torch.Tensor]]:
        if write_keys.ndim != 3 or write_values.ndim != 3:
            raise ValueError("write_keys and write_values must have shape [B,H,D]")
        if write_keys.shape != write_values.shape:
            raise ValueError("write_keys and write_values must have identical shapes")
        if write_keys.shape[1:] != (self.heads, self.dim):
            raise ValueError("write tensor dimensions do not match memory configuration")
        batch_size = write_keys.shape[0]
        if write_mask is None:
            mask = torch.ones(batch_size, device=write_keys.device, dtype=torch.bool)
        else:
            if write_mask.shape != (batch_size,):
                raise ValueError("write_mask must have shape [B]")
            mask = write_mask.to(device=write_keys.device, dtype=torch.bool)

        # A committed observation is one likelihood factor. The data protocol's
        # write_mask, not a learned soft gate, decides whether the observation is
        # present. This keeps the posterior and prequential evidence exact.
        weight = mask.unsqueeze(-1).expand(-1, self.heads).float()
        features = self.encode(write_keys)
        targets = write_values.float()

        # Stationary association model: do not forget observations unless the
        # generative model explicitly includes drift/change points.
        covariance_prior = state.covariance

        p_phi = torch.einsum("bhfg,bhg->bhf", covariance_prior, features)
        leverage = torch.einsum("bhf,bhf->bh", features, p_phi).clamp_min(0.0)
        prediction = torch.einsum("bhfd,bhf->bhd", state.mean, features)
        residual = targets - prediction
        denom = 1.0 + weight * leverage

        # Exact prequential Student-t NLL before incorporating the observation.
        # This is exposed for optional auxiliary optimization/diagnostics.
        safe_scale = state.scale.clamp_min(1e-8)
        log_prob = (
            torch.lgamma(state.shape.unsqueeze(-1) + 0.5)
            - torch.lgamma(state.shape.unsqueeze(-1))
            - 0.5 * torch.log(2.0 * torch.pi * safe_scale * (1.0 + leverage.unsqueeze(-1)))
            - (state.shape.unsqueeze(-1) + 0.5)
            * torch.log1p(
                residual.square()
                / (2.0 * safe_scale * (1.0 + leverage.unsqueeze(-1)))
            )
        )
        innovation_nll = -log_prob * weight.unsqueeze(-1)

        cov_new, mean_new, shape_new, scale_new, _ = self.nig_rls_update(
            covariance_prior,
            state.mean,
            state.shape,
            state.scale,
            features,
            targets,
            weight,
        )
        new_state = PredictiveMemoryState(
            covariance=cov_new,
            mean=mean_new,
            shape=shape_new,
            scale=scale_new,
            observations=state.observations + weight,
            last_read=state.last_read,
            last_log_variance=state.last_log_variance,
            pending_key=state.pending_key,
            pending_key_valid=state.pending_key_valid,
            steps=state.steps,
        )
        diagnostics = {
            "write_weight": weight,
            "write_leverage": leverage,
            "innovation_nll": innovation_nll,
            "innovation_residual": residual,
        }
        return new_state, diagnostics

    @staticmethod
    def step_complete(state: PredictiveMemoryState) -> PredictiveMemoryState:
        return PredictiveMemoryState(
            covariance=state.covariance,
            mean=state.mean,
            shape=state.shape,
            scale=state.scale,
            observations=state.observations,
            last_read=state.last_read,
            last_log_variance=state.last_log_variance,
            pending_key=state.pending_key,
            pending_key_valid=state.pending_key_valid,
            steps=state.steps + 1,
        )
