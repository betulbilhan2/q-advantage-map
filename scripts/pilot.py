"""4. gun, adim 4: pilot (5 pilot tohumu, pilot_dev kumesi). TEST KUMESI KULLANILMAZ.

Kilitli secimle (secim.json) her model x N, PILOT_SEEDS (9000-9004) ile nihai
kurala gore egitilir: tohumun alt kumesinde, N'in tamaminda, secilen adim
sayisi kadar, erken durdurmasiz. Tahminler pilot_dev'de alinir.

Olculenler (teklif IP1):
  * tohumlar arasi F1 ortalamasi / standart sapmasi, basarisiz kosu sayisi
    (F1 < analysis.failed_run_threshold_f1),
  * esli fark Delta = F1(VQC-AMP) - F1(en iyi butce-esit rakip) ve standart
    sapmasi; buna gore TOST icin %80 guce gereken tohum sayisi
    (gercek fark 0 varsayimiyla, alfa = 0.05),
  * tek bir modelin pilot_dev F1 standart hatasi (5000 bootstrap; epsilon
    gerekcesindeki ~0.010 degerinin kontrolu),
  * CV skoru ile pilot_dev F1'in karsilastirmasi.
5 tohum kucuk bir pilottur; guc tahmini kaba bir yol gostericidir.

Kaldigi yerden devam eder: biten kosular $DATA_ROOT/results/pilot/runs.jsonl'da.
Cikti: $DATA_ROOT/results/pilot/pilot_ozet.json
"""

from __future__ import annotations

import json
import _common  # noqa: F401
from _common import print_summary

import numpy as np

from qam import paths as P
from qam.config import load_config
from qam.data import load_features
from qam.search import read_log
from qam.seeds import BOOTSTRAP_SEED, PILOT_SEEDS
from qam.stats import bootstrap_se, seeds_needed_tost as seeds_needed
from qam.train import fit_k2_lr, metrics, predict_proba, train_gradient

def main() -> None:
    cfg = load_config()
    eps = float(cfg["analysis"]["epsilon"])
    fail_thr = float(cfg["analysis"]["failed_run_threshold_f1"])
    sel_path = P.results_dir() / "secim.json"
    if not sel_path.exists():
        raise SystemExit("HATA: secim.json yok. Once 3. adimi (secim) calistir.")
    sel = json.loads(sel_path.read_text(encoding="utf-8"))["selection"]
    feats = load_features()
    dev = feats.idx("pilot_dev")
    x_dev, y_dev = feats.xhat[dev], feats.y[dev]

    pdir = P.results_dir() / "pilot"
    (pdir / "preds").mkdir(parents=True, exist_ok=True)
    runs_path = pdir / "runs.jsonl"
    done = {(r["model"], r["N"], r["seed"]): r for r in read_log(runs_path)}

    conds = sorted(sel["conditions"].values(), key=lambda c: (c["model"] == "vqc_amp", c["N"], c["model"]))
    total = len(conds) * len(PILOT_SEEDS)
    k = 0
    for c in conds:
        for seed in PILOT_SEEDS:
            k += 1
            key = (c["model"], c["N"], seed)
            if key in done:
                continue
            idx = feats.train_subset(c["N"], seed)
            x, y = feats.xhat[idx], feats.y[idx]
            if c["model"] == "k2_lr":
                m, info = fit_k2_lr(c["params"]["C"], x, y)
                secs, steps = info["seconds"], None
            else:
                m, res = train_gradient(c["model"], c["params"], x, y, seed,
                                        n_steps=c["final_steps"], record_train_loss=False)
                secs, steps = res.seconds, res.steps_run
            p = predict_proba(m, x_dev)
            np.save(pdir / "preds" / f"{c['model']}_N{c['N']}_s{seed}.npy", p)
            rec = {"model": c["model"], "N": c["N"], "seed": seed, "steps": steps, "seconds": secs,
                   **{f"dev_{a}": b for a, b in metrics(y_dev, p).items()},
                   "train_f1": metrics(y, predict_proba(m, x))["f1_macro"]}
            with open(runs_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            done[key] = rec
            print(f"  [{k:3d}/{total}] {c['model']:8s} N={c['N']:5d} tohum={seed} "
                  f"pilot_dev_F1={rec['dev_f1_macro']:.4f} ({secs:.1f} sn)", flush=True)

    # ---- Analiz ----
    by = {}
    for (m, n, s), r in done.items():
        by.setdefault((m, n), {})[s] = r
    out = {"conditions": {}, "delta": {}, "bootstrap_se": {}}
    items = {}
    for c in conds:
        rs = by[(c["model"], c["N"])]
        f = np.array([rs[s]["dev_f1_macro"] for s in PILOT_SEEDS])
        d = {"mean": float(f.mean()), "sd": float(f.std(ddof=1)), "min": float(f.min()),
             "n_failed": int((f < fail_thr).sum()), "cv_f1": c["cv_f1"],
             "cv_minus_pilot": float(c["cv_f1"] - f.mean()),
             "mean_train_f1": float(np.mean([rs[s]["train_f1"] for s in PILOT_SEEDS]))}
        out["conditions"][f"{c['model']}|{c['N']}"] = d
        items[f"{c['model']} N={c['N']}"] = (
            f"pilot_dev_F1={d['mean']:.4f} ± {d['sd']:.4f} (min {d['min']:.3f}, basarisiz {d['n_failed']}/5) "
            f"| CV_F1={d['cv_f1']:.4f} | egitim_F1={d['mean_train_f1']:.3f}")

    sds = []
    for n_str, rival in sel["best_rival"].items():
        n = int(n_str)
        q = by[("vqc_amp", n)]
        rv = by[(rival, n)]
        delta = np.array([q[s]["dev_f1_macro"] - rv[s]["dev_f1_macro"] for s in PILOT_SEEDS])
        sd = float(delta.std(ddof=1))
        sds.append(sd)
        out["delta"][n_str] = {"rival": rival, "mean": float(delta.mean()), "sd": sd,
                               "seeds_needed_80pct": seeds_needed(sd, eps)}
        items[f"Delta N={n} (VQC - {rival})"] = (
            f"{delta.mean():+.4f} ± {sd:.4f} | %80 guc icin gereken tohum ~ {seeds_needed(sd, eps)}")

    n_max = max(int(v) for v in cfg["n_levels"])
    for m in sorted({c["model"] for c in conds}):
        p = np.load(pdir / "preds" / f"{m}_N{n_max}_s{PILOT_SEEDS[0]}.npy")
        out["bootstrap_se"][m] = bootstrap_se(y_dev, (p > 0.5).astype(int),
                                              int(cfg["analysis"]["bootstrap_iterations"]), BOOTSTRAP_SEED)
    se_mean = float(np.mean(list(out["bootstrap_se"].values())))
    out["bootstrap_se_mean"] = se_mean
    out["epsilon"] = eps
    out["note"] = "5 pilot tohumu, pilot_dev kumesi; test kullanilmadi. Guc tahmini kaba bir yol gostericidir."
    (pdir / "pilot_ozet.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    items[f"tek_model_F1_standart_hatasi (bootstrap, N={n_max})"] = (
        f"ortalama {se_mean:.4f} (teklifteki varsayim ~0.010; epsilon = {eps})")
    items["en_buyuk_Delta_sd -> gereken tohum"] = (
        f"{max(sds):.4f} -> {seeds_needed(max(sds), eps)} (planlanan: 20)")
    items["toplam_basarisiz_kosu"] = sum(d["n_failed"] for d in out["conditions"].values())
    items["cikti"] = str(pdir / "pilot_ozet.json")
    print_summary("gun4_pilot", items)


if __name__ == "__main__":
    main()
