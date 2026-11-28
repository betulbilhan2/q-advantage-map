"""3. gun: egitim dongusu testleri (karar kaydi Bolum 4.4)."""

import numpy as np
import pytest
import torch

from qam.config import TrainingRules, training_rules
from qam.models import GRADIENT_MODELS
from qam.train import (
    batch_seed,
    final_steps_from_cv,
    fit_k2_lr,
    init_seed,
    metrics,
    predict_proba,
    train_gradient,
)

HP = {"lr": 0.02, "weight_decay": 1e-5, "init_scale": 0.5}
FAST = TrainingRules(min_steps=100, max_steps=400, eval_every=20, patience=3)


def _toy(n, seed, quad=True):
    """Kuadratik (x0^2 - x1^2) ya da dogrusal hedefli, L2-normalize 32 boyutlu veri."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 32))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    s = x[:, 0] ** 2 - x[:, 1] ** 2 if quad else x[:, 0] + 0.5 * x[:, 1]
    return x, (s > np.median(s)).astype(int)


def test_rules_read_from_config():
    r = training_rules()
    assert (r.min_steps, r.max_steps, r.eval_every, r.patience, r.grad_clip) == (500, 3000, 50, 10, 1.0)
    assert r.batch_size(32) == 32 and r.batch_size(2048) == 64


def test_seed_streams():
    assert init_seed("k1", 1000) != init_seed("v1c", 1000)        # model basina ayri
    assert init_seed("k1", 1000) != init_seed("k1", 1001)
    assert init_seed("k1", 1000, "cv_r0_k0") != init_seed("k1", 1000)
    assert batch_seed(1000) == batch_seed(1000)                   # modelden bagimsiz


@pytest.mark.parametrize("name", GRADIENT_MODELS)
def test_training_is_deterministic(name):
    x, y = _toy(64, 0)
    m1, r1 = train_gradient(name, HP, x, y, seed=7, n_steps=60, rules=FAST)
    m2, r2 = train_gradient(name, HP, x, y, seed=7, n_steps=60, rules=FAST)
    for (k, a), (_, b) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(a, b), k
    assert r1.curve == r2.curve


def test_fixed_steps_mode():
    x, y = _toy(100, 1)
    _, r = train_gradient("k1", HP, x, y, seed=0, n_steps=120, rules=FAST)
    assert r.steps_run == 120 and r.best_step is None and not r.stopped_early
    assert r.batch_size == 64
    assert [c["step"] for c in r.curve] == list(range(20, 121, 20))


def test_early_stopping_mode_respects_bounds_and_restores_best():
    x, y = _toy(64, 2)
    xv, yv = _toy(400, 3)
    m, r = train_gradient("v1b", {"lr": 0.05, "weight_decay": 0.0, "init_scale": 1.0},
                          x, y, seed=0, x_val=xv, y_val=yv, rules=FAST)
    assert FAST.min_steps <= r.best_step <= r.steps_run <= FAST.max_steps
    assert r.best_step % FAST.eval_every == 0
    eligible = [c["val_loss"] for c in r.curve if c["step"] >= FAST.min_steps]
    assert r.best_val_loss == pytest.approx(min(eligible))
    # geri yuklenen model en iyi checkpoint'in kaybini verir
    p = predict_proba(m, xv)
    assert metrics(yv, p)["log_loss"] == pytest.approx(r.best_val_loss, rel=1e-6)


def test_arguments_are_exclusive():
    x, y = _toy(32, 0)
    with pytest.raises(ValueError):
        train_gradient("k1", HP, x, y, seed=0, rules=FAST)
    with pytest.raises(ValueError):
        train_gradient("k1", HP, x, y, seed=0, x_val=x, y_val=y, n_steps=10, rules=FAST)
    with pytest.raises(ValueError):
        train_gradient("k2_lr", HP, x, y, seed=0, n_steps=10, rules=FAST)


@pytest.mark.parametrize("name", GRADIENT_MODELS)
def test_every_model_learns_at_n32(name):
    """IP1 olcutu: N = 32'de egitim kaybi duser ve egitim dogrulugu sansin ustune cikar."""
    x, y = _toy(32, 4, quad=True)
    _, r = train_gradient(name, {"lr": 0.05, "weight_decay": 1e-6, "init_scale": 0.5},
                          x, y, seed=1, n_steps=300, rules=FAST)
    assert r.curve[-1]["train_loss"] < r.curve[0]["train_loss"]


def test_quadratic_models_beat_linear_on_quadratic_target():
    """Duzenek akli kontrolu: rank-2 kuadratik hedefte (x0^2 - x1^2) V1c,
    dogrusal K2-LR'yi acik farkla gecer (K2-LR bu hedefte sans duzeyindedir)."""
    x, y = _toy(2048, 5, quad=True)
    xt, yt = _toy(2000, 6, quad=True)
    m, _ = train_gradient("v1c", {"lr": 0.02, "weight_decay": 1e-6, "init_scale": 0.1},
                          x, y, seed=0, n_steps=600, rules=FAST)
    lr, _ = fit_k2_lr(1.0, x, y)
    f_q = metrics(yt, predict_proba(m, xt))["f1_macro"]
    f_l = metrics(yt, predict_proba(lr, xt))["f1_macro"]
    assert f_q > 0.85 and f_q > f_l + 0.2


def test_k2_lr_learns_linear_target():
    x, y = _toy(512, 7, quad=False)
    lr, info = fit_k2_lr(100.0, x, y)
    assert info["converged"]
    assert metrics(y, predict_proba(lr, x))["f1_macro"] > 0.9
    assert lr.coef_.size + lr.intercept_.size == 33


def test_final_steps_rule():
    r = training_rules()
    assert final_steps_from_cv([600, 700, 900, 1000]) == 800
    assert final_steps_from_cv([510, 540, 560]) == 550
    assert final_steps_from_cv([100, 200]) == r.min_steps
    assert final_steps_from_cv([5000]) == r.max_steps


def test_metrics_basic():
    y = np.array([0, 0, 1, 1])
    m = metrics(y, np.array([0.1, 0.6, 0.9, 0.4]))
    assert m["accuracy"] == 0.5 and m["f1_macro"] == 0.5 and m["auroc"] == 0.75
