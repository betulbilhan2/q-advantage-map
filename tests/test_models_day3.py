"""3. gun: model ailesi (K1, K2-LR, V1c, V1b) testleri.

Parametre sayilari karar kaydindaki degerlerle (configs/hatexplain_e1.yaml)
ayni mi; kuadratik vekiller tanimlarindaki izsiz forma esit mi."""

import numpy as np
import pytest
import torch

from qam.config import load_config
from qam.models import ALL_MODELS, GRADIENT_MODELS, V1b, V1c, build_model, head_param_count

TOL = 1e-10


def _xs(n=128, seed=5):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 32))
    return torch.tensor(x / np.linalg.norm(x, axis=1, keepdims=True))


@pytest.mark.parametrize("name", ALL_MODELS)
def test_param_counts_match_config(name):
    assert head_param_count(name) == load_config()["models"][name]


def test_budget_equal_rivals_in_range():
    """Butce-esit: K1'in (66) 0.4-2.5 kati; V1b disarida."""
    cfg = load_config()
    k1 = cfg["models"]["k1"]
    for name in cfg["budget_equal_rivals"]:
        assert 0.4 * k1 <= cfg["models"][name] <= 2.5 * k1
    assert cfg["models"][cfg["absolute_reference"]] > 2.5 * k1


@pytest.mark.parametrize("name", GRADIENT_MODELS)
def test_output_shape_dtype_and_init_determinism(name):
    x = _xs()
    a = build_model(name, 0.5, torch.Generator().manual_seed(11))
    b = build_model(name, 0.5, torch.Generator().manual_seed(11))
    c = build_model(name, 0.5, torch.Generator().manual_seed(12))
    ya, yb, yc = a(x), b(x), c(x)
    assert ya.shape == (len(x), 2) and ya.dtype == torch.float64
    assert torch.equal(ya, yb)
    assert not torch.allclose(ya, yc)


def test_v1c_equals_traceless_rank2_form():
    m = V1c(init_scale=0.7, generator=torch.Generator().manual_seed(3))
    x = _xs()
    S0 = m.s_matrix()
    f_def = torch.einsum("bj,jk,bk->b", x, S0, x) + m.d
    assert (m.decision(x) - f_def).abs().max().item() < TOL
    assert abs(torch.trace(S0).item()) < TOL
    assert (S0 - S0.T).abs().max().item() < TOL
    # rank(S0 + tr/32 I) = rank(bb^T - cc^T) <= 2
    S = torch.outer(m.b, m.b) - torch.outer(m.c, m.c)
    assert torch.linalg.matrix_rank(S).item() <= 2


def test_v1b_equals_traceless_form_plus_bias():
    m = V1b(init_scale=0.7, generator=torch.Generator().manual_seed(4))
    x = _xs()
    S0, c = m.s_matrix(), m.bias()
    f_def = torch.einsum("bj,jk,bk->b", x, S0, x) + c
    assert (m.decision(x) - f_def).abs().max().item() < TOL
    assert abs(torch.trace(S0).item()) < TOL
    S = m.full_matrix()
    assert (S - S.T).abs().max().item() == 0.0


def test_quadratic_logits_are_binary_logistic():
    """(0, f) logitleri: softmax_1 = sigmoid(f)."""
    m = V1c(init_scale=0.5, generator=torch.Generator().manual_seed(1))
    x = _xs()
    p = torch.softmax(m(x), dim=1)[:, 1]
    assert (p - torch.sigmoid(m.decision(x))).abs().max().item() < TOL


@pytest.mark.parametrize("name", GRADIENT_MODELS)
def test_gradients_finite_for_every_parameter(name):
    m = build_model(name, 0.5, torch.Generator().manual_seed(0))
    x = _xs()
    y = (x[:, 0] > 0).long()
    torch.nn.functional.cross_entropy(m(x), y).backward()
    for p in m.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().sum() > 0
