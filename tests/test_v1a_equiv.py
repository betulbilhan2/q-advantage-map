"""V1a (kuadratik form) VQC-AMP'nin logit farkini birebir uretir; parametre sayisi 42."""

import numpy as np
import torch

from qam.models import VQCAmp, count_params, v1a_logit_diff, v1a_s_eff

TOL = 1e-6


def _xs(n=200, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 32))
    return torch.tensor(x / np.linalg.norm(x, axis=1, keepdims=True))


def test_param_count_vqc():
    assert count_params(VQCAmp()) == 42


def test_v1a_equals_vqc_at_init():
    g = torch.Generator().manual_seed(1)
    m = VQCAmp(generator=g)
    x = _xs()
    logits = m(x).detach()
    diff = logits[:, 1] - logits[:, 0]
    assert (v1a_logit_diff(m, x) - diff).abs().max().item() < TOL


def test_v1a_equals_vqc_after_training():
    g = torch.Generator().manual_seed(2)
    m = VQCAmp(generator=g)
    x = _xs(256)
    y = (x[:, 0] * x[:, 1] > 0).long()
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    for _ in range(30):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(m(x), y)
        loss.backward()
        opt.step()
    logits = m(x).detach()
    assert (v1a_logit_diff(m, x) - (logits[:, 1] - logits[:, 0])).abs().max().item() < TOL
    S = v1a_s_eff(m)
    assert (S - S.T).abs().max().item() < TOL
    assert abs(torch.trace(S).item()) < TOL
