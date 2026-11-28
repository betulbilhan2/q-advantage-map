"""5 kubitlik durum vektoru simulatoru (analitik rejim).

PennyLane konvansiyonlariyla birebir:
  * Tel sirasi: wire 0 en anlamli bit (big-endian). |b0 b1 b2 b3 b4>,
    indeks k = b0*16 + b1*8 + b2*4 + b3*2 + b4.
  * AmplitudeEmbedding(normalize=True): |psi> = x / ||x||.
  * StronglyEntanglingLayers(weights[L, n, 3]): her katmanda once her tele
    Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi), sonra
    i = 0..n-1 icin CNOT(i, (i + r) mod n), r = (l mod (n - 1)) + 1.

Analitik rejimde girdi gercek oldugu icin
    q_i = <psi|U^dagger Z_i U|psi> = x_hat^T S_i x_hat,   S_i = Re(U^dagger Z_i U).
Karar kaydi Bolum 4; teklif 4.3.2 ve 4.3.5.
"""

from __future__ import annotations

import torch

N_QUBITS = 5
DIM = 2 ** N_QUBITS
CDTYPE = torch.complex128
RDTYPE = torch.float64


def default_ranges(n_layers: int, n_wires: int = N_QUBITS) -> list[int]:
    """PennyLane StronglyEntanglingLayers varsayilan CNOT menzilleri."""
    return [(l % (n_wires - 1)) + 1 for l in range(n_layers)]


def rot_matrix(phi: torch.Tensor, theta: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi), 2x2 karmasik."""
    c = torch.cos(theta / 2).to(CDTYPE)
    s = torch.sin(theta / 2).to(CDTYPE)
    ep = torch.exp(-0.5j * (phi + omega).to(CDTYPE))   # e^{-i(phi+omega)/2}
    em = torch.exp(0.5j * (phi - omega).to(CDTYPE))    # e^{ i(phi-omega)/2}
    row0 = torch.stack([ep * c, -em * s])
    row1 = torch.stack([em.conj() * s, ep.conj() * c])
    return torch.stack([row0, row1])


def _apply_1q(state: torch.Tensor, gate: torch.Tensor, wire: int, n: int) -> torch.Tensor:
    """state: (2,)*n + (B,) tensor; tek kubitlik kapiyi 'wire' ekseninde uygular."""
    state = torch.movedim(state, wire, 0)
    shp = state.shape
    state = (gate @ state.reshape(2, -1)).reshape(shp)
    return torch.movedim(state, 0, wire)


def _apply_cnot(state: torch.Tensor, control: int, target: int) -> torch.Tensor:
    """CNOT: control = 1 dilimini target ekseninde ters cevirir."""
    idx1 = [slice(None)] * state.dim()
    idx1[control] = 1
    sub = state[tuple(idx1)]
    t = target if target < control else target - 1      # control ekseni dustu
    flipped = torch.flip(sub, dims=[t])
    idx0 = [slice(None)] * state.dim()
    idx0[control] = 0
    return torch.stack([state[tuple(idx0)], flipped], dim=control)


def sel_unitary(weights: torch.Tensor, ranges: list[int] | None = None) -> torch.Tensor:
    """StronglyEntanglingLayers'in 32x32 birim matrisi U(theta).

    weights: (L, 5, 3) gercek tensor (autograd destekli)."""
    n_layers, n_wires, _ = weights.shape
    assert n_wires == N_QUBITS
    ranges = ranges or default_ranges(n_layers, n_wires)
    # Birim matrisin sutunlarini durum olarak tasiyoruz: (2,)*n + (32,)
    state = torch.eye(DIM, dtype=CDTYPE, device=weights.device).reshape((2,) * n_wires + (DIM,))
    for l in range(n_layers):
        for i in range(n_wires):
            g = rot_matrix(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2])
            state = _apply_1q(state, g, i, n_wires)
        r = ranges[l]
        for i in range(n_wires):
            state = _apply_cnot(state, i, (i + r) % n_wires)
    return state.reshape(DIM, DIM)


def z_signs(n_wires: int = N_QUBITS, device=None) -> torch.Tensor:
    """(32, 5) matris: z[k, i] = +1 (bit_i(k) = 0) / -1 (bit_i(k) = 1), wire 0 MSB."""
    k = torch.arange(2 ** n_wires, device=device)
    bits = torch.stack([(k >> (n_wires - 1 - i)) & 1 for i in range(n_wires)], dim=1)
    return (1 - 2 * bits).to(RDTYPE)


def expvals(xhat: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    """Analitik <Z_i>: xhat (B, 32) gercek, normalize; U (32, 32). Cikti (B, 5)."""
    psi = xhat.to(CDTYPE) @ U.transpose(0, 1)      # psi_b = U x_b
    probs = psi.real ** 2 + psi.imag ** 2
    return probs @ z_signs(device=xhat.device)


def s_matrices(U: torch.Tensor) -> torch.Tensor:
    """S_i = Re(U^dagger Z_i U), (5, 32, 32) gercek simetrik, izsiz."""
    z = z_signs(device=U.device).to(CDTYPE)        # (32, 5)
    Ud = U.conj().transpose(0, 1)
    out = []
    for i in range(z.shape[1]):
        out.append((Ud @ (z[:, i, None] * U)).real)
    return torch.stack(out)
