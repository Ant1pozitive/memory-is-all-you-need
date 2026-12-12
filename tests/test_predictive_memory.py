import torch
import torch.nn.functional as F

from config import BaseConfig
from model.memnet import MemNet
from model.predictive_memory import PredictivePosteriorMemory


def repeated(x: torch.Tensor, heads: int) -> torch.Tensor:
    return x.unsqueeze(1).expand(-1, heads, -1).contiguous()


def small_config():
    cfg = BaseConfig()
    cfg.device = "cpu"
    cfg.model.vocab_size = 12
    cfg.model.embed_dim = 16
    cfg.model.hidden_dim = 32
    cfg.model.num_layers = 1
    cfg.model.num_heads_attn = 4
    cfg.model.max_seq_len = 128
    cfg.memory.architecture = "predictive_bayes"
    cfg.memory.dim = 8
    cfg.memory.heads = 2
    cfg.memory.feature_dim = 12
    cfg.task.num_pairs = 3
    cfg.task.num_queries = 2
    cfg.task.delay_len = 4
    return cfg


def test_recursive_nig_update_matches_batch_closed_form():
    torch.manual_seed(7)
    batch, heads, feature_dim, value_dim, n = 1, 1, 6, 3, 11
    prior_variance, a0, b0 = 0.8, 2.5, 1.2
    x = F.normalize(torch.randn(n, feature_dim), dim=-1)
    y = torch.randn(n, value_dim)

    covariance = torch.eye(feature_dim).view(1, 1, feature_dim, feature_dim)
    covariance = covariance * prior_variance
    mean = torch.zeros(batch, heads, feature_dim, value_dim)
    shape = torch.full((batch, heads), a0)
    scale = torch.full((batch, heads, value_dim), b0)

    for index in range(n):
        covariance, mean, shape, scale, _ = PredictivePosteriorMemory.nig_rls_update(
            covariance,
            mean,
            shape,
            scale,
            x[index].view(1, 1, feature_dim),
            y[index].view(1, 1, value_dim),
            torch.ones(batch, heads),
        )

    precision_batch = torch.eye(feature_dim) / prior_variance + x.T @ x
    covariance_batch = torch.linalg.inv(precision_batch)
    mean_batch = covariance_batch @ x.T @ y
    shape_batch = a0 + n / 2.0
    scale_batch = torch.full((value_dim,), b0) + 0.5 * (
        y.square().sum(dim=0)
        - (mean_batch * (precision_batch @ mean_batch)).sum(dim=0)
    )

    assert torch.allclose(covariance[0, 0], covariance_batch, atol=2e-6, rtol=2e-6)
    assert torch.allclose(mean[0, 0], mean_batch, atol=2e-6, rtol=2e-6)
    assert torch.allclose(shape, torch.full_like(shape, shape_batch), atol=1e-6)
    assert torch.allclose(scale[0, 0], scale_batch, atol=3e-6, rtol=3e-6)


def test_nig_update_is_exact_noop_for_zero_weight():
    torch.manual_seed(8)
    p = torch.eye(4).view(1, 1, 4, 4)
    m = torch.randn(1, 1, 4, 3)
    a = torch.full((1, 1), 2.5)
    b = torch.ones(1, 1, 3)
    x = torch.randn(1, 1, 4)
    y = torch.randn(1, 1, 3)
    updated = PredictivePosteriorMemory.nig_rls_update(
        p, m, a, b, x, y, torch.zeros(1, 1)
    )
    for old, new in zip((p, m, a, b), updated[:4]):
        assert torch.equal(old, new)


def test_posterior_covariance_remains_symmetric_positive_definite():
    torch.manual_seed(9)
    memory = PredictivePosteriorMemory(dim=8, heads=2, feature_dim=10)
    state = memory.initial_state(3, torch.device("cpu"), torch.float32)
    for _ in range(30):
        keys = torch.randn(3, 2, 8)
        values = torch.randn(3, 2, 8)
        gates = torch.rand(3, 2)
        state, _ = memory.write(state, keys, values)
    assert torch.allclose(
        state.covariance, state.covariance.transpose(-1, -2), atol=1e-6
    )
    eigenvalues = torch.linalg.eigvalsh(state.covariance)
    assert torch.isfinite(eigenvalues).all()
    assert eigenvalues.min().item() > 0.0


def test_predictive_variance_is_higher_for_unobserved_feature_direction():
    memory = PredictivePosteriorMemory(dim=8, heads=2, feature_dim=8)
    state = memory.initial_state(1, torch.device("cpu"), torch.float32)
    # Use two orthogonal features in the exact Bayesian update.
    phi_seen = torch.zeros(1, 2, 8)
    phi_seen[..., 0] = 1.0
    target = torch.randn(1, 2, 8)
    state.covariance, state.mean, state.shape, state.scale, _ = (
        memory.nig_rls_update(
            state.covariance, state.mean, state.shape, state.scale,
            phi_seen, target, torch.ones(1, 2),
        )
    )
    seen_leverage = torch.einsum(
        "bhf,bhfg,bhg->bh", phi_seen, state.covariance, phi_seen
    )
    phi_unseen = torch.zeros_like(phi_seen)
    phi_unseen[..., 1] = 1.0
    unseen_leverage = torch.einsum(
        "bhf,bhfg,bhg->bh", phi_unseen, state.covariance, phi_unseen
    )
    assert (seen_leverage < unseen_leverage).all()


def test_conflicting_same_key_observations_increase_noise_posterior():
    memory = PredictivePosteriorMemory(dim=4, heads=1, feature_dim=4)
    state = memory.initial_state(1, torch.device("cpu"), torch.float32)
    phi = torch.zeros(1, 1, 4)
    phi[..., 0] = 1.0

    def update(current, value):
        cov, mean, shape, scale, _ = memory.nig_rls_update(
            current.covariance, current.mean, current.shape, current.scale,
            phi, torch.full((1, 1, 4), value), torch.ones(1, 1),
        )
        current.covariance, current.mean = cov, mean
        current.shape, current.scale = shape, scale
        return current

    state = update(state, 1.0)
    variance_after_one = state.scale / (state.shape.unsqueeze(-1) - 1.0)
    state = update(state, -1.0)
    variance_after_conflict = state.scale / (state.shape.unsqueeze(-1) - 1.0)
    assert (variance_after_conflict > variance_after_one).all()


def test_memory_read_write_and_diagnostics_are_finite():
    torch.manual_seed(10)
    memory = PredictivePosteriorMemory(dim=8, heads=2, feature_dim=12)
    state = memory.initial_state(2, torch.device("cpu"), torch.float32)
    keys = torch.randn(2, 2, 8)
    values = torch.randn(2, 2, 8)
    state, write_diag = memory.write(state, keys, values)
    read, log_var, state, read_diag = memory.read(state, keys)
    assert read.shape == (2, 8)
    assert log_var.shape == (2,)
    assert torch.isfinite(read).all() and torch.isfinite(log_var).all()
    assert torch.isfinite(write_diag["innovation_nll"]).all()
    assert torch.isfinite(read_diag["predictive_variance"]).all()
    assert state.observations.sum().item() == 4.0


def test_masked_batch_write_does_not_change_posterior():
    memory = PredictivePosteriorMemory(dim=8, heads=2, feature_dim=12)
    state = memory.initial_state(2, torch.device("cpu"), torch.float32)
    keys = torch.randn(2, 2, 8)
    values = torch.randn(2, 2, 8)
    updated, _ = memory.write(
        state, keys, values, write_mask=torch.tensor([True, False])
    )
    assert updated.observations[0].sum().item() > 0
    assert updated.observations[1].sum().item() == 0
    assert torch.equal(updated.covariance[1], state.covariance[1])
    assert torch.equal(updated.mean[1], state.mean[1])


def test_predictive_memory_has_finite_gradients_through_updates():
    torch.manual_seed(11)
    memory = PredictivePosteriorMemory(dim=8, heads=2, feature_dim=12)
    state = memory.initial_state(1, torch.device("cpu"), torch.float32)
    keys = torch.randn(1, 2, 8, requires_grad=True)
    values = torch.randn(1, 2, 8, requires_grad=True)
    state, _ = memory.write(state, keys, values)
    read, log_variance, _, _ = memory.read(state, keys)
    loss = read.square().mean() + log_variance.square().mean()
    loss.backward()
    assert memory.feature_encoder[0].weight.grad is not None
    assert torch.isfinite(memory.feature_encoder[0].weight.grad).all()
    assert keys.grad is not None and torch.isfinite(keys.grad).all()
    assert values.grad is not None and torch.isfinite(values.grad).all()


def test_default_memnet_uses_predictive_memory_and_streams():
    cfg = small_config()
    model = MemNet(cfg).eval()
    first = torch.randint(0, cfg.model.vocab_size - 2, (2, 5))
    second = torch.randint(0, cfg.model.vocab_size - 2, (2, 5))
    with torch.no_grad():
        _, _, _, state = model(first, return_state=True)
        _, _, _, state = model(second, memory_state=state, return_state=True)
    assert state.steps == 10
    assert state.last_read.shape == (2, cfg.memory.dim)
    assert state.last_log_variance.shape == (2,)
    assert state.covariance.shape == (2, cfg.memory.heads, cfg.memory.feature_dim, cfg.memory.feature_dim)


def test_pair_binding_updates_predictive_posterior_only_on_value_position():
    cfg = small_config()
    model = MemNet(cfg).eval()
    inputs = torch.tensor([[2, 3, 4], [2, 3, 4]])
    write_mask = torch.tensor([[False, True, False], [False, True, False]])
    key_mask = torch.tensor([[True, False, False], [True, False, False]])
    with torch.no_grad():
        _, _, _, state = model(
            inputs, write_mask=write_mask, write_key_mask=key_mask, return_state=True
        )
    assert state.observations.sum(dim=-1).gt(0).all()
    assert not state.pending_key_valid.any()


def test_predictive_memnet_forward_backward_and_auxiliary():
    cfg = small_config()
    model = MemNet(cfg)
    inputs = torch.randint(0, cfg.model.vocab_size - 2, (2, 12))
    write_mask = torch.ones_like(inputs, dtype=torch.bool)
    logits, reconstruction, auxiliary, state = model(
        inputs, return_attn=True, write_mask=write_mask, return_state=True
    )
    assert logits.shape == (2, 12, cfg.model.vocab_size)
    assert reconstruction.shape == (2, 12, cfg.model.embed_dim)
    assert auxiliary["predictive_variance"].shape == (2, 12, cfg.memory.heads, cfg.memory.dim)
    assert auxiliary["posterior_leverage"].shape == (2, 12, cfg.memory.heads)
    assert auxiliary["innovation_nll"].shape == (2, 12, cfg.memory.heads, cfg.memory.dim)
    loss = logits.square().mean() + reconstruction.square().mean()
    loss.backward()
    assert model.controller.embed.weight.grad is not None
    assert torch.isfinite(model.controller.embed.weight.grad).all()
    assert state.steps == 12


def test_mosaic_remains_available_as_explicit_baseline():
    cfg = small_config()
    cfg.memory.architecture = "mosaic"
    model = MemNet(cfg).eval()
    x = torch.randint(0, cfg.model.vocab_size - 2, (1, 5))
    with torch.no_grad():
        logits, _, _, state = model(x, return_state=True)
    assert logits.shape == (1, 5, cfg.model.vocab_size)
    assert state.stm.occupancy.shape == (1, cfg.memory.stm_slots)


def test_prequential_student_t_nll_equals_batch_marginal_evidence():
    """The online predictive log score must telescope to exact batch evidence."""
    torch.manual_seed(12)
    memory = PredictivePosteriorMemory(
        dim=6,
        heads=1,
        feature_dim=5,
        prior_variance=0.8,
        prior_shape=2.5,
        prior_predictive_variance=1.0,
    )
    state = memory.initial_state(1, torch.device("cpu"), torch.float32)
    keys = torch.randn(9, 1, 6)
    values = torch.randn(9, 1, 6)
    features = memory.encode(keys).squeeze(1)
    online_nll = 0.0
    for index in range(keys.shape[0]):
        state, diagnostics = memory.write(
            state,
            keys[index : index + 1],
            values[index : index + 1],
        )
        online_nll += diagnostics["innovation_nll"].sum().item()

    x = features
    y = values.squeeze(1)
    n = x.shape[0]
    prior_cov = torch.eye(memory.feature_dim) * memory.prior_variance
    prior_precision = torch.linalg.inv(prior_cov)
    posterior_precision = prior_precision + x.T @ x
    posterior_cov = torch.linalg.inv(posterior_precision)
    posterior_mean = posterior_cov @ x.T @ y
    a0 = memory.prior_shape
    b0 = memory.prior_scale
    an = a0 + n / 2.0
    bn = torch.full((memory.dim,), b0) + 0.5 * (
        y.square().sum(dim=0)
        - (posterior_mean * (posterior_precision @ posterior_mean)).sum(dim=0)
    )
    logdet_prior_cov = torch.linalg.slogdet(prior_cov)[1]
    logdet_post_cov = torch.linalg.slogdet(posterior_cov)[1]
    batch_nll = 0.0
    for output_dim in range(memory.dim):
        batch_nll += (
            n / 2.0 * torch.log(torch.tensor(2.0 * torch.pi))
            + 0.5 * logdet_prior_cov
            - 0.5 * logdet_post_cov
            - a0 * torch.log(torch.tensor(b0))
            + an * torch.log(bn[output_dim])
            + torch.lgamma(torch.tensor(a0))
            - torch.lgamma(torch.tensor(an))
        ).item()
    assert abs(online_nll - batch_nll) < 2e-4


def test_predictive_bayes_remains_a_selectable_baseline():
    cfg = BaseConfig()
    cfg.memory.architecture = "predictive_bayes"
    assert cfg.memory.architecture == "predictive_bayes"
    assert cfg.memory.feature_dim > 0
    assert cfg.memory.lambda_memory_nll >= 0


def test_initial_memory_signal_matches_empty_posterior_read():
    torch.manual_seed(101)
    memory = PredictivePosteriorMemory(
        dim=8, heads=2, feature_dim=12, prior_variance=0.7,
        prior_shape=3.0, prior_predictive_variance=1.7,
    )
    state = memory.initial_state(3, torch.device("cpu"), torch.float32)
    query = torch.randn(3, 2, 8)
    _, log_variance, _, _ = memory.read(state, query)
    assert torch.allclose(state.last_log_variance, log_variance, atol=1e-6, rtol=1e-6)


def test_all_false_write_mask_is_exact_full_state_noop():
    memory = PredictivePosteriorMemory(dim=8, heads=2, feature_dim=12)
    state = memory.initial_state(2, torch.device("cpu"), torch.float32)
    keys = torch.randn(2, 2, 8)
    values = torch.randn(2, 2, 8)
    updated, diagnostics = memory.write(
        state, keys, values, write_mask=torch.zeros(2, dtype=torch.bool)
    )
    for name in (
        "covariance", "mean", "shape", "scale", "observations",
        "last_read", "last_log_variance", "pending_key", "pending_key_valid",
    ):
        assert torch.equal(getattr(updated, name), getattr(state, name))
    assert diagnostics["innovation_nll"].count_nonzero().item() == 0


def test_predictive_state_detach_preserves_values_and_breaks_graph():
    memory = PredictivePosteriorMemory(dim=8, heads=2, feature_dim=12)
    state = memory.initial_state(1, torch.device("cpu"), torch.float32)
    keys = torch.randn(1, 2, 8, requires_grad=True)
    values = torch.randn(1, 2, 8, requires_grad=True)
    state, _ = memory.write(state, keys, values)
    detached = state.detach()
    assert detached.steps == state.steps
    assert torch.equal(detached.covariance, state.covariance)
    assert torch.equal(detached.mean, state.mean)
    assert not detached.mean.requires_grad
    assert not detached.covariance.requires_grad


def test_bayesian_posterior_mean_equals_kernel_ridge_predictor():
    torch.manual_seed(2028)
    n, n_test, feature_dim, value_dim = 19, 7, 8, 3
    prior_variance = 0.6
    x = F.normalize(torch.randn(n, feature_dim), dim=-1)
    x_test = F.normalize(torch.randn(n_test, feature_dim), dim=-1)
    y = torch.randn(n, value_dim)

    precision = torch.eye(feature_dim) / prior_variance + x.T @ x
    primal_weights = torch.linalg.solve(precision, x.T @ y)
    gram = prior_variance * (x @ x.T)
    dual = torch.linalg.solve(gram + torch.eye(n), y)
    dual_prediction = prior_variance * (x_test @ x.T) @ dual
    primal_prediction = x_test @ primal_weights
    assert torch.allclose(primal_prediction, dual_prediction, atol=2e-6, rtol=2e-6)


def test_student_t_diagnostics_satisfy_exact_predictive_variance_identity():
    memory = PredictivePosteriorMemory(
        dim=6, heads=2, feature_dim=10, prior_shape=3.0,
        prior_variance=0.8, prior_predictive_variance=1.3,
    )
    state = memory.initial_state(2, torch.device("cpu"), torch.float32)
    keys = torch.randn(2, 2, 6)
    state, _ = memory.write(state, keys, torch.randn_like(keys))
    _, _, _, diagnostics = memory.read(state, keys)
    df = diagnostics["predictive_degrees_of_freedom"].unsqueeze(-1)
    scale_squared = diagnostics["predictive_scale_squared"]
    variance_from_student_t = scale_squared * df / (df - 2.0)
    assert torch.allclose(
        variance_from_student_t, diagnostics["predictive_variance"],
        atol=1e-6, rtol=1e-6,
    )
