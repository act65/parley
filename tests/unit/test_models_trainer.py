"""Unit + numerical: models' losses/metrics against hand-written versions; the trainer's K local
steps against a manual SGD loop; no retracing across calls with new data."""
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from deai.models import CNN, MLP, Model, make_model
from deai.trainer import Trainer, make_optimizer


def _reg_model():
    return Model(MLP(depth=2, width=8, n_out=2), (3,), "regression")


def test_regression_loss_and_metrics_match_numpy(key):
    m = _reg_model()
    p = m.init(key)
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(5, 3)).astype(np.float32), rng.normal(size=(5, 2)).astype(np.float32)
    out = np.asarray(m.apply(p, x))
    expect = np.mean(np.sum((out - y) ** 2, axis=1))
    np.testing.assert_allclose(m.loss(p, x, y), expect, rtol=1e-5)
    np.testing.assert_allclose(m.metrics(p, x, y)["mse"], expect, rtol=1e-5)
    with pytest.raises(ValueError):
        m.loss(p, x, y[:, :1])


def test_classification_loss_and_accuracy_match_numpy(key):
    m = Model(MLP(depth=2, width=8, n_out=4), (3,), "classification")
    p = m.init(key)
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(7, 3)).astype(np.float32), rng.integers(0, 4, size=7).astype(np.int32)
    logits = np.asarray(m.apply(p, x), np.float64)
    logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    np.testing.assert_allclose(m.loss(p, x, y), -logp[np.arange(7), y].mean(), rtol=1e-5)
    np.testing.assert_allclose(m.metrics(p, x, y)["accuracy"], np.mean(logits.argmax(1) == y))


def test_cnn_accepts_with_and_without_channel_axis(key):
    m = make_model({"name": "cnn", "depth": 1, "width": 4}, (28, 28, 1), 62, "classification")
    p = m.init(key)
    x = np.random.default_rng(0).random((2, 28, 28)).astype(np.float32)
    np.testing.assert_allclose(m.apply(p, x), m.apply(p, x[..., None]), rtol=1e-6)
    assert m.apply(p, x).shape == (2, 62)


def test_local_update_equals_manual_sgd(key):
    """K steps of the scanned, jitted update == K hand-written SGD steps with an independent loss."""
    m, lr, K = _reg_model(), 0.05, 4
    tr = Trainer(m, optax.sgd(lr))
    p0 = m.init(key)
    rng = np.random.default_rng(2)
    xs, ys = rng.normal(size=(K, 6, 3)).astype(np.float32), rng.normal(size=(K, 6, 2)).astype(np.float32)

    def loss(p, x, y):  # written independently of Model.loss
        return jnp.sum((m.network.apply(p, x) - y) ** 2) / x.shape[0]

    p = p0
    for k in range(K):
        g = jax.grad(loss)(p, xs[k], ys[k])
        p = jax.tree.map(lambda a, b: a - lr * b, p, g)
    got, _, losses = tr.local_update(p0, tr.init_opt_state(p0), xs, ys)
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(p)):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    assert losses.shape == (K,)
    np.testing.assert_allclose(losses[0], loss(p0, xs[0], ys[0]), rtol=1e-5)


def test_no_retrace_with_new_data(key):
    """Data are arguments, not closures: new data of the same shape reuse the compiled function."""
    m = _reg_model()
    tr = Trainer(m, optax.sgd(0.01))
    p = m.init(key)
    s = tr.init_opt_state(p)
    rng = np.random.default_rng(3)
    for _ in range(4):
        p, s, _ = tr.local_update(p, s, rng.normal(size=(2, 5, 3)).astype(np.float32),
                                  rng.normal(size=(2, 5, 2)).astype(np.float32))
    assert tr._update._cache_size() == 1


def test_evaluate_chunking_is_sample_weighted(key):
    m = _reg_model()
    p = m.init(key)
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=(23, 3)).astype(np.float32), rng.normal(size=(23, 2)).astype(np.float32)
    whole = Trainer(m, optax.sgd(0.1), eval_chunk=1000).evaluate(p, x, y)
    chunked = Trainer(m, optax.sgd(0.1), eval_chunk=7).evaluate(p, x, y)
    np.testing.assert_allclose(chunked["mse"], whole["mse"], rtol=1e-5)


def test_make_optimizer_and_model_errors():
    assert isinstance(make_optimizer("adam", 1e-3), optax.GradientTransformation)
    with pytest.raises(ValueError):
        make_optimizer("lbfgs", 1.0)
    with pytest.raises(ValueError):
        make_model({"name": "transformer"}, (3,), 1, "regression")
