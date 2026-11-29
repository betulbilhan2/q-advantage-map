"""KT1: PyTorch simulatoru PennyLane ile <= 1e-6 farkla ayni (float64).

Teklif KT1 / karar kaydi Bolum 4. Rastgele 20 parametre seti ve 100 girdi.
"""

import numpy as np
import pennylane as qml
import pytest
import torch

from qam import sim

TOL = 1e-6
N_THETA = 20
N_X = 100

dev = qml.device("default.qubit", wires=sim.N_QUBITS)


@qml.qnode(dev)
def _pl_circuit(x, w):
    qml.AmplitudeEmbedding(x, wires=range(sim.N_QUBITS), normalize=True)
    qml.StronglyEntanglingLayers(w, wires=range(sim.N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(sim.N_QUBITS)]


def _thetas():
    rng = np.random.default_rng(2026)
    return [rng.uniform(0, 2 * np.pi, size=(2, sim.N_QUBITS, 3)) for _ in range(N_THETA)]


def _xs():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(N_X, sim.DIM))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_single_gate_conventions():
    """Tek kapi duzeyinde: Rot ve CNOT tel sirasi."""
    w = np.zeros((1, sim.N_QUBITS, 3))
    w[0, 0] = [0.3, 1.1, -0.7]
    U = sim.sel_unitary(torch.tensor(w)).numpy()
    Upl = qml.matrix(qml.StronglyEntanglingLayers(w, wires=range(sim.N_QUBITS)))
    assert np.abs(U - Upl).max() < TOL


@pytest.mark.parametrize("k", range(N_THETA))
def test_unitary_matches_pennylane(k):
    w = _thetas()[k]
    U = sim.sel_unitary(torch.tensor(w)).numpy()
    Upl = qml.matrix(qml.StronglyEntanglingLayers(w, wires=range(sim.N_QUBITS)))
    assert np.abs(U - Upl).max() < TOL
    assert np.abs(U.conj().T @ U - np.eye(sim.DIM)).max() < TOL


@pytest.mark.parametrize("k", range(0, N_THETA, 5))
def test_expvals_match_pennylane(k):
    w = _thetas()[k]
    xs = _xs()
    q = sim.expvals(torch.tensor(xs), sim.sel_unitary(torch.tensor(w))).numpy()
    qpl = np.array([_pl_circuit(x, w) for x in xs])
    assert np.abs(q - qpl).max() < TOL


def test_s_matrices_properties():
    w = torch.tensor(_thetas()[0])
    S = sim.s_matrices(sim.sel_unitary(w))
    xs = torch.tensor(_xs())
    q_quad = torch.einsum("bi,kij,bj->bk", xs, S, xs)
    q_sim = sim.expvals(xs, sim.sel_unitary(w))
    assert (q_quad - q_sim).abs().max().item() < TOL
    assert (S - S.transpose(1, 2)).abs().max().item() < TOL          # simetrik
    assert S.diagonal(dim1=1, dim2=2).sum(-1).abs().max().item() < TOL  # izsiz


def test_gradients_flow():
    w = torch.tensor(_thetas()[1], requires_grad=True)
    q = sim.expvals(torch.tensor(_xs()), sim.sel_unitary(w))
    q.sum().backward()
    assert w.grad is not None and torch.isfinite(w.grad).all()


@pytest.mark.parametrize("k", range(N_THETA))
def test_fast_unitary_equals_reference(k):
    """4. gundeki hizli yazim, 2. gunde dogrulanan kapi kapi yazimla ayni."""
    w = torch.tensor(_thetas()[k])
    assert (sim.sel_unitary(w) - sim.sel_unitary_reference(w)).abs().max().item() < 1e-12


def test_fast_unitary_gradients_equal_reference():
    w1 = torch.tensor(_thetas()[3], requires_grad=True)
    w2 = torch.tensor(_thetas()[3], requires_grad=True)
    xs = torch.tensor(_xs())
    sim.expvals(xs, sim.sel_unitary(w1)).sum().backward()
    sim.expvals(xs, sim.sel_unitary_reference(w2)).sum().backward()
    assert (w1.grad - w2.grad).abs().max().item() < 1e-10


@pytest.mark.parametrize("n_layers", [1, 3, 4, 5])
def test_fast_unitary_other_depths_match_pennylane(n_layers):
    rng = np.random.default_rng(n_layers)
    w = rng.uniform(0, 2 * np.pi, size=(n_layers, sim.N_QUBITS, 3))
    Upl = qml.matrix(qml.StronglyEntanglingLayers(w, wires=range(sim.N_QUBITS)))
    assert np.abs(sim.sel_unitary(torch.tensor(w)).numpy() - Upl).max() < TOL
