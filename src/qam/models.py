"""Model ailesi. Butun modeller ayni girdiyi gorur: x_hat (B, 32), float64.

Gun 2: VQC-AMP ve V1a (dogrulama vekili).
Gun 3: K1, K2-LR, V1c, V1b ve ortak fabrika (build_model).

Dondurulmus PCA kosulunda (bitirmenin tek kosulu) kafa parametre sayilari:
    vqc_amp 42, k1 66, k2_lr 33, v1c 65, v1b 528.
V1-diag yalnizca egitilebilir darbogaz blogunda anlamlidir (TUBITAK donemi);
burada tanimlanmaz.

Butun gradyanla egitilen modeller ayni arayuzu kullanir:
    forward(x_hat (B, 32)) -> logit (B, 2), float64.
K2-LR sklearn ile egitilir (train.py); burada yalnizca parametre sayisi tanimlidir.

Karar kaydi Bolum 4.
"""

from __future__ import annotations

import math

import numpy as np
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


# --------------------------------------------------------------------------
# Gun 3: klasik kontroller ve kuadratik form vekilleri
# --------------------------------------------------------------------------

DIM = sim.DIM   # 32


class K1(nn.Module):
    """K1, dondurulmus PCA kosulu: ReLU(x_hat) -> Linear(32, 2).

    On calismadaki BottleneckMLP'nin (768 -> 32, ReLU, Linear(32, 2)) kafasi;
    darbogaz burada sabit PCA oldugu icin kafa parcali dogrusaldir.
    Parametre: 32*2 + 2 = 66."""

    name = "k1"

    def __init__(self, init_scale: float = 1.0, generator: torch.Generator | None = None):
        super().__init__()
        self.linear = nn.Linear(DIM, 2, dtype=sim.RDTYPE)
        _reset_linear(self.linear, init_scale, generator)

    def forward(self, xhat: torch.Tensor) -> torch.Tensor:
        return self.linear(torch.relu(xhat))


def _logits_from_diff(f: torch.Tensor) -> torch.Tensor:
    """Tek skaler karar fonksiyonunu iki sinifli logite cevirir: (0, f).
    softmax(0, f)_1 = sigmoid(f); cross-entropy ikili lojistik kayba esittir."""
    return torch.stack([torch.zeros_like(f), f], dim=1)


def _traceless(S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """S -> (S - tr(S)/d * I, tr(S)/d). ||x_hat|| = 1 oldugu icin
    x_hat^T S x_hat = x_hat^T S_0 x_hat + tr(S)/d; iz bileseni sabit terime esittir."""
    shift = torch.diagonal(S).sum() / S.shape[0]
    return S - shift * torch.eye(S.shape[0], dtype=S.dtype, device=S.device), shift


class V1c(nn.Module):
    """V1c, dusuk ranklı izsiz kuadratik vekil:

        f(x) = x_hat^T S_0 x_hat + d,   S = b b^T - c c^T,   S_0 = S - tr(S)/32 * I.

    Parametre: b (32) + c (32) + d (1) = 65 (K1'in 66'siyla eslenik).
    Baslangic: b, c ~ N(0, s) ve d = 0; boylece baslangictaki |f| ~ s olur
    (VQC-AMP'nin baslangic logit buyuklugune yakin). b = c = 0 bir eyer noktasi
    oldugu icin sifir baslangic kullanilmaz."""

    name = "v1c"

    def __init__(self, init_scale: float = 1.0, generator: torch.Generator | None = None):
        super().__init__()
        std = math.sqrt(init_scale)
        self.b = nn.Parameter(torch.randn(DIM, generator=generator, dtype=sim.RDTYPE) * std)
        self.c = nn.Parameter(torch.randn(DIM, generator=generator, dtype=sim.RDTYPE) * std)
        self.d = nn.Parameter(torch.zeros((), dtype=sim.RDTYPE))

    def s_matrix(self) -> torch.Tensor:
        """Izsiz S_0 (32 x 32), raporlama icin."""
        S = torch.outer(self.b, self.b) - torch.outer(self.c, self.c)
        return _traceless(S)[0]

    def decision(self, xhat: torch.Tensor) -> torch.Tensor:
        # x^T (bb^T - cc^T) x = (b.x)^2 - (c.x)^2; iz kaymasi = (|b|^2 - |c|^2)/32
        shift = (self.b @ self.b - self.c @ self.c) / DIM
        return (xhat @ self.b) ** 2 - (xhat @ self.c) ** 2 - shift + self.d

    def forward(self, xhat: torch.Tensor) -> torch.Tensor:
        return _logits_from_diff(self.decision(xhat))


class V1b(nn.Module):
    """V1b, izsiz tam kuadratik vekil (mutlak referans):

        f(x) = x_hat^T S_0 x_hat + c,   S_0 simetrik, tr(S_0) = 0.

    Parametrizasyon: simetrik S'nin ust ucgeni (diyagonal dahil) = 32*33/2 = 528
    serbest parametre, ayri bir sabit terim yok. ||x_hat|| = 1 oldugu icin
    x_hat^T S x_hat = x_hat^T S_0 x_hat + tr(S)/32 esitligi gecerlidir; yani
    S'nin iz bileseni c'nin ta kendisidir (S_0: 527 serbestlik + c: 1 = 528).
    Bu yazim, diyagonaldeki bir elemani ozel kilmadan (simetrik) ayni fonksiyon
    sinifini verir.
    Baslangic: ust ucgen ~ N(0, (s / sqrt(2))^2), boylece baslangic |f| ~ s."""

    name = "v1b"

    def __init__(self, init_scale: float = 1.0, generator: torch.Generator | None = None):
        super().__init__()
        iu = torch.triu_indices(DIM, DIM)
        self.register_buffer("_iu", iu, persistent=False)
        n = iu.shape[1]  # 528
        self.theta = nn.Parameter(torch.randn(n, generator=generator, dtype=sim.RDTYPE) * init_scale / math.sqrt(2))

    def full_matrix(self) -> torch.Tensor:
        S = torch.zeros(DIM, DIM, dtype=self.theta.dtype, device=self.theta.device)
        S = S.index_put((self._iu[0], self._iu[1]), self.theta)
        return S + S.T - torch.diag(torch.diagonal(S))

    def s_matrix(self) -> torch.Tensor:
        """Izsiz S_0 (raporlama icin)."""
        return _traceless(self.full_matrix())[0]

    def bias(self) -> torch.Tensor:
        """Esdeger sabit terim c = tr(S)/32."""
        return _traceless(self.full_matrix())[1]

    def decision(self, xhat: torch.Tensor) -> torch.Tensor:
        S = self.full_matrix()
        return torch.einsum("bj,jk,bk->b", xhat, S, xhat)

    def forward(self, xhat: torch.Tensor) -> torch.Tensor:
        return _logits_from_diff(self.decision(xhat))


# K2-LR sklearn ile egitilir; parametre sayisi: 32 agirlik + 1 yanlilik.
K2_LR_PARAMS = DIM + 1

GRADIENT_MODELS = ("vqc_amp", "k1", "v1c", "v1b")
ALL_MODELS = ("vqc_amp", "k1", "k2_lr", "v1c", "v1b")

_REGISTRY = {"vqc_amp": VQCAmp, "k1": K1, "v1c": V1c, "v1b": V1b}


def build_model(name: str, init_scale: float, generator: torch.Generator) -> nn.Module:
    """Gradyanla egitilen modeller icin tek giris noktasi."""
    if name not in _REGISTRY:
        raise ValueError(f"bilinmeyen gradyan modeli: {name} (K2-LR icin train.fit_k2_lr)")
    return _REGISTRY[name](init_scale=init_scale, generator=generator)


def head_param_count(name: str) -> int:
    if name == "k2_lr":
        return K2_LR_PARAMS
    return count_params(build_model(name, 1.0, torch.Generator().manual_seed(0)))
