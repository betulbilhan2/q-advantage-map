"""Model ailesi. Butun modeller ayni girdiyi gorur: x_hat (B, 32), float64.

Gun 2: VQC-AMP ve V1a (dogrulama vekili).
Gun 3: K1, K2-LR, V1c, V1b, V1-diag eklenecek.

Karar kaydi Bolum 4.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from . import sim


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class VQCAmp(nn.Module):
    """VQC-AMP: genlik kodlama -> 2 katman StronglyEntanglingLayers ->
    5 Pauli-Z beklenen degeri -> Linear(5, 2). Kafa: 30 + 12 = 42 parametre."""

    name = "vqc_amp"

    def __init__(self, n_layers: int = 2, init_scale: float = 1.0, generator: torch.Generator | None = None):
        super().__init__()
        self.n_layers = n_layers
        w = torch.rand(n_layers, sim.N_QUBITS, 3, generator=generator, dtype=sim.RDTYPE)
        self.weights = nn.Parameter(w * 2 * math.pi * init_scale)        # U(0, 2*pi*s)
        self.readout = nn.Linear(sim.N_QUBITS, 2, dtype=sim.RDTYPE)
        _reset_linear(self.readout, init_scale, generator)

    def unitary(self) -> torch.Tensor:
        return sim.sel_unitary(self.weights)

    def expvals(self, xhat: torch.Tensor) -> torch.Tensor:
        return sim.expvals(xhat, self.unitary())

    def forward(self, xhat: torch.Tensor) -> torch.Tensor:
        return self.readout(self.expvals(xhat))


def v1a_logit_diff(model: VQCAmp, xhat: torch.Tensor) -> torch.Tensor:
    """V1a: egitilmis VQC'nin karar fonksiyonunu klasik kuadratik form olarak hesaplar.

        f(x) = x_hat^T S_eff x_hat + c,  S_eff = sum_i v_i S_i,
        v_i = W[1, i] - W[0, i],  c = b[1] - b[0],  S_i = Re(U^dagger Z_i U).

    Ciktisi VQC'nin logit farki (logit_1 - logit_0) ile ayni olmalidir (KT1)."""
    with torch.no_grad():
        S = sim.s_matrices(model.unitary())                  # (5, 32, 32)
        W, b = model.readout.weight, model.readout.bias      # (2, 5), (2,)
        v = W[1] - W[0]
        c = b[1] - b[0]
        S_eff = torch.einsum("i,ijk->jk", v, S)
        return torch.einsum("bj,jk,bk->b", xhat, S_eff, xhat) + c


def v1a_s_eff(model: VQCAmp) -> torch.Tensor:
    """Raporlama icin S_eff (32 x 32, simetrik, izsiz)."""
    with torch.no_grad():
        S = sim.s_matrices(model.unitary())
        W = model.readout.weight
        return torch.einsum("i,ijk->jk", W[1] - W[0], S)


def _reset_linear(layer: nn.Linear, scale: float, generator: torch.Generator | None) -> None:
    """PyTorch varsayilan baslangici (Kaiming-uniform benzeri U(-1/sqrt(fan_in), +)) x olcek."""
    bound = scale / math.sqrt(layer.in_features)
    with torch.no_grad():
        layer.weight.copy_((torch.rand(layer.weight.shape, generator=generator, dtype=layer.weight.dtype) * 2 - 1) * bound)
        layer.bias.copy_((torch.rand(layer.bias.shape, generator=generator, dtype=layer.bias.dtype) * 2 - 1) * bound)
