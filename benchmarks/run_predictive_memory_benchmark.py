"""Mathematical verification for Predictive Posterior Memory.

This is not a language-model leaderboard benchmark. It checks that recursive
updates match their closed-form Bayesian posterior and compares posterior
regression with an unnormalised Hebbian outer-product memory on data generated
from the assumed linear-Gaussian model.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from model.predictive_memory import PredictivePosteriorMemory


def closed_form_verification(seed: int = 2026) -> dict:
    torch.manual_seed(seed)
    n, feature_dim, value_dim = 40, 16, 8
    prior_variance, a0, b0 = 0.7, 2.5, 0.8
    x = F.normalize(torch.randn(n, feature_dim), dim=-1)
    y = torch.randn(n, value_dim)

    covariance = torch.eye(feature_dim).unsqueeze(0).unsqueeze(0) * prior_variance
    mean = torch.zeros(1, 1, feature_dim, value_dim)
    shape = torch.full((1, 1), a0)
    scale = torch.full((1, 1, value_dim), b0)
    for i in range(n):
        covariance, mean, shape, scale, _ = PredictivePosteriorMemory.nig_rls_update(
            covariance,
            mean,
            shape,
            scale,
            x[i].view(1, 1, feature_dim),
            y[i].view(1, 1, value_dim),
            torch.ones(1, 1),
        )

    precision = torch.eye(feature_dim) / prior_variance + x.T @ x
    covariance_exact = torch.linalg.inv(precision)
    mean_exact = covariance_exact @ x.T @ y
    shape_exact = torch.tensor(a0 + n / 2.0)
    scale_exact = torch.full((value_dim,), b0) + 0.5 * (
        y.square().sum(dim=0)
        - (mean_exact * (precision @ mean_exact)).sum(dim=0)
    )
    return {
        "n_observations": n,
        "feature_dim": feature_dim,
        "value_dim": value_dim,
        "max_covariance_abs_error": float((covariance[0, 0] - covariance_exact).abs().max()),
        "max_posterior_mean_abs_error": float((mean[0, 0] - mean_exact).abs().max()),
        "max_inverse_gamma_scale_abs_error": float((scale[0, 0] - scale_exact).abs().max()),
        "shape_abs_error": float((shape[0, 0] - shape_exact).abs()),
    }


def primal_dual_ridge_equivalence(seed: int = 2028) -> dict:
    """Check Bayesian posterior mean against primal and dual kernel ridge."""
    torch.manual_seed(seed)
    n, n_test, feature_dim, value_dim = 31, 13, 9, 4
    prior_variance = 0.7
    x = F.normalize(torch.randn(n, feature_dim), dim=-1)
    x_test = F.normalize(torch.randn(n_test, feature_dim), dim=-1)
    y = torch.randn(n, value_dim)

    precision = torch.eye(feature_dim) / prior_variance + x.T @ x
    posterior_mean = torch.linalg.solve(precision, x.T @ y)
    ridge_mean = torch.linalg.solve(
        x.T @ x + torch.eye(feature_dim) / prior_variance, x.T @ y
    )

    # Kernel/dual form for k(x,x') = prior_variance * <x,x'>.
    gram = prior_variance * (x @ x.T)
    dual_coefficients = torch.linalg.solve(gram + torch.eye(n), y)
    dual_prediction = prior_variance * (x_test @ x.T) @ dual_coefficients
    primal_prediction = x_test @ posterior_mean
    return {
        "n_observations": n,
        "feature_dim": feature_dim,
        "value_dim": value_dim,
        "max_posterior_vs_ridge_weight_error": float((posterior_mean - ridge_mean).abs().max()),
        "max_primal_vs_dual_prediction_error": float((primal_prediction - dual_prediction).abs().max()),
    }


def interference_regression(seed: int = 2027) -> dict:
    torch.manual_seed(seed)
    n_train, n_test, feature_dim, value_dim = 256, 512, 32, 12
    # An anisotropic feature distribution creates correlated coordinates, where
    # an unnormalised outer-product memory suffers cross-talk.
    scales = torch.linspace(0.15, 2.0, feature_dim)
    x_train = F.normalize(torch.randn(n_train, feature_dim) * scales, dim=-1)
    x_test = F.normalize(torch.randn(n_test, feature_dim) * scales, dim=-1)
    w_true = torch.randn(feature_dim, value_dim) / math.sqrt(feature_dim)
    noise_std = 0.05
    y_train = x_train @ w_true + noise_std * torch.randn(n_train, value_dim)
    y_test = x_test @ w_true

    prior_variance = 1.0
    precision = torch.eye(feature_dim) / prior_variance + x_train.T @ x_train
    posterior_covariance = torch.linalg.inv(precision)
    posterior_mean = posterior_covariance @ x_train.T @ y_train
    bayes_prediction = x_test @ posterior_mean

    # A common fast-weight / Hebbian outer-product baseline. It has no covariance
    # correction, so correlated features interfere with one another.
    hebbian_weights = x_train.T @ y_train
    hebbian_prediction = x_test @ hebbian_weights

    return {
        "train_examples": n_train,
        "test_examples": n_test,
        "feature_dim": feature_dim,
        "value_dim": value_dim,
        "noise_std": noise_std,
        "bayesian_posterior_mse": float((bayes_prediction - y_test).square().mean()),
        "hebbian_outer_product_mse": float((hebbian_prediction - y_test).square().mean()),
        "posterior_state_floats": int(feature_dim * feature_dim + feature_dim * value_dim),
        "posterior_state_independent_of_history_length": True,
    }


def main() -> None:
    result = {
        "benchmark_type": "closed_form_bayesian_verification_and_synthetic_linear_regression",
        "closed_form": closed_form_verification(),
        "primal_dual_ridge_equivalence": primal_dual_ridge_equivalence(),
        "interference_stress": interference_regression(),
        "interpretation": (
            "Closed-form equality verifies exact posterior bookkeeping under the model. "
            "Synthetic regression only validates the assumed linear-Gaussian regime; "
            "it does not establish superiority on language or canonical MQAR benchmarks."
        ),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
