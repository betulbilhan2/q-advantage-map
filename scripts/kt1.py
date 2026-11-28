"""2. gun: KT1 dogrulama raporu (rapordaki Tablo 3).

PyTorch simulatoru ve V1a, PennyLane VQC-AMP ciktisini <= 1e-6 farkla
(float64) uretiyor mu? Gercek x_hat girdileriyle (havuzdan 100 ornek) ve
20 rastgele parametre setiyle olculur.

Cikti: $DATA_ROOT/results/kt1.json
"""

from __future__ import annotations

import json
import time

import _common  # noqa: F401
from _common import print_summary

import numpy as np
import pandas as pd
import pennylane as qml
import torch

from qam import paths as P
from qam import sim
from qam.models import VQCAmp, v1a_logit_diff

TOL = 1e-6
N_THETA = 20
N_X = 100


def main() -> None:
    fdir = P.features_dir()
    xhat_all = np.load(fdir / "xhat_32.npy")
    splits = pd.read_csv(P.SPLITS_FILE, dtype={"post_id": str})
    pool_idx = np.flatnonzero(splits["split"].to_numpy() == "pool")
    rng = np.random.default_rng(2026)
    xs = xhat_all[rng.choice(pool_idx, size=N_X, replace=False)]

    dev = qml.device("default.qubit", wires=sim.N_QUBITS)

    @qml.qnode(dev)
    def circuit(x, w):
        qml.AmplitudeEmbedding(x, wires=range(sim.N_QUBITS), normalize=True)
        qml.StronglyEntanglingLayers(w, wires=range(sim.N_QUBITS))
        return [qml.expval(qml.PauliZ(i)) for i in range(sim.N_QUBITS)]

    rows = []
    t_sim = t_pl = 0.0
    for k in range(N_THETA):
        g = torch.Generator().manual_seed(10_000 + k)
        model = VQCAmp(generator=g)
        w = model.weights.detach().numpy()
        x_t = torch.tensor(xs)

        t0 = time.time()
        U = model.unitary().detach()
        q = sim.expvals(x_t, U).numpy()
        logits = model(x_t).detach()
        t_sim += time.time() - t0

        t0 = time.time()
        U_pl = qml.matrix(qml.StronglyEntanglingLayers(w, wires=range(sim.N_QUBITS)))
        q_pl = np.array([circuit(x, w) for x in xs])
        t_pl += time.time() - t0

        W = model.readout.weight.detach().numpy()
        b = model.readout.bias.detach().numpy()
        logit_pl = q_pl @ W.T + b
        f_v1a = v1a_logit_diff(model, x_t).numpy()

        rows.append(
            {
                "theta_set": k,
                "U_maxabs": float(np.abs(U.numpy() - U_pl).max()),
                "q_maxabs": float(np.abs(q - q_pl).max()),
                "logit_maxabs": float(np.abs(logits.numpy() - logit_pl).max()),
                "v1a_vs_pennylane_maxabs": float(np.abs(f_v1a - (logit_pl[:, 1] - logit_pl[:, 0])).max()),
            }
        )

    df = pd.DataFrame(rows)
    worst = {c: float(df[c].max()) for c in df.columns if c != "theta_set"}
    passed = all(v <= TOL for v in worst.values())
    out = {
        "tolerance": TOL,
        "n_theta": N_THETA,
        "n_x": N_X,
        "input": "x_hat (gercek, havuzdan rastgele 100)",
        "dtype": "float64",
        "pennylane": qml.__version__,
        "torch": torch.__version__,
        "worst": worst,
        "passed": passed,
        "seconds_pytorch": round(t_sim, 3),
        "seconds_pennylane": round(t_pl, 3),
        "per_theta": rows,
    }
    P.results_dir().joinpath("kt1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print_summary(
        "kt1",
        {
            "sonuc": "GECTI" if passed else "KALDI",
            "esik": TOL,
            "U_en_buyuk_fark": f"{worst['U_maxabs']:.2e}",
            "q_en_buyuk_fark": f"{worst['q_maxabs']:.2e}",
            "logit_en_buyuk_fark": f"{worst['logit_maxabs']:.2e}",
            "V1a_PennyLane_en_buyuk_fark": f"{worst['v1a_vs_pennylane_maxabs']:.2e}",
            "sure (PyTorch / PennyLane, sn)": (round(t_sim, 2), round(t_pl, 2)),
            "pennylane_surumu": qml.__version__,
            "cikti": str(P.results_dir() / "kt1.json"),
        },
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
