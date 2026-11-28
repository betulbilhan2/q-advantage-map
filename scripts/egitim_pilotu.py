"""3. gun: egitim dongusu pilotu (IP1 olcutu + kosu suresi olcumu).

Bes modelin her biri gercek x_hat uzerinde, N = 32 ve N = 2048'de, tek bir
pilot tohumuyla (9000) ve sabit varsayilan hiperparametrelerle bir kez egitilir.
Dogrulama ve erken durdurma pilot_dev kumesiyle yapilir. TEST KUMESINE DOKUNULMAZ.

Olculenler:
  * IP1 olcutu: N = 32'de butun modellerin egitim kaybi duser ve egitim
    dogrulugu sans duzeyinin (0.5) ustune cikar. Saglanmazsa betik hata verir.
  * Adim basina sure ve 4. gun (arama) / 6. gun (400 nihai egitim) icin
    kaba sure tahmini.
Buradaki pilot_dev F1 degerleri bir sonuc degildir: hiperparametre aramasi
yapilmamistir; yalnizca duzenegin calistigini gosterir.

Cikti: $DATA_ROOT/results/gun3_egitim_pilotu.json
"""

from __future__ import annotations

import json
import platform
import time

import _common  # noqa: F401
from _common import print_summary

import numpy as np
import pandas as pd
import torch

from qam import paths as P
from qam.config import load_config, training_rules
from qam.data import nested_subset
from qam.models import ALL_MODELS, head_param_count
from qam.seeds import E1_SEEDS, PILOT_SEEDS
from qam.train import fit_k2_lr, metrics, predict_proba, train_gradient

N_PILOT = (32, 2048)
DEFAULT_HP = {"lr": 1e-2, "weight_decay": 1e-4, "init_scale": 0.3}
DEFAULT_C = 1.0


def main() -> None:
    cfg = load_config()
    rules = training_rules()
    xhat = np.load(P.features_dir() / "xhat_32.npy")
    splits = pd.read_csv(P.SPLITS_FILE, dtype={"post_id": str})
    if len(splits) != len(xhat):
        raise SystemExit(f"HATA: xhat ({len(xhat)}) ve bolme dosyasi ({len(splits)}) uzunlugu farkli.")
    y_all = splits["label"].to_numpy().astype(int)
    split = splits["split"].to_numpy()
    pool_idx = np.flatnonzero(split == "pool")
    dev_idx = np.flatnonzero(split == "pilot_dev")
    x_dev, y_dev = xhat[dev_idx], y_all[dev_idx]
    seed = PILOT_SEEDS[0]

    rows, curves = [], {}
    for n in N_PILOT:
        sub = pool_idx[nested_subset(y_all[pool_idx], n, seed)]
        x_tr, y_tr = xhat[sub], y_all[sub]
        for name in ALL_MODELS:
            if name == "k2_lr":
                model, info = fit_k2_lr(DEFAULT_C, x_tr, y_tr)
                tr = metrics(y_tr, predict_proba(model, x_tr))
                rec = {"model": name, "N": n, "hparams": {"C": DEFAULT_C}, "steps_run": None,
                       "best_step": None, "stopped_early": None, "seconds": info["seconds"],
                       "sec_per_step": None, "converged": info["converged"],
                       "train_loss_first": None, "train_loss_last": tr["log_loss"]}
            else:
                model, res = train_gradient(name, DEFAULT_HP, x_tr, y_tr, seed,
                                            x_val=x_dev, y_val=y_dev, rules=rules)
                tr = metrics(y_tr, predict_proba(model, x_tr))
                rec = {"model": name, "N": n, "hparams": DEFAULT_HP, "steps_run": res.steps_run,
                       "best_step": res.best_step, "stopped_early": res.stopped_early,
                       "seconds": res.seconds, "sec_per_step": res.seconds / res.steps_run,
                       "train_loss_first": res.curve[0]["train_loss"],
                       "train_loss_last": res.curve[-1]["train_loss"]}
                curves[f"{name}_N{n}"] = res.curve
            dv = metrics(y_dev, predict_proba(model, x_dev))
            rec.update({"head_params": head_param_count(name),
                        "train_acc": tr["accuracy"], "train_f1": tr["f1_macro"],
                        "dev_f1": dv["f1_macro"], "dev_auroc": dv["auroc"]})
            rows.append(rec)
            print(f"[N={n:5d}] {name:8s} adim={rec['steps_run']!s:>5} en_iyi={rec['best_step']!s:>5} "
                  f"sure={rec['seconds']:6.1f}sn  egitim_dogr={rec['train_acc']:.3f}  "
                  f"pilot_dev_F1={rec['dev_f1']:.3f}", flush=True)

    df = pd.DataFrame(rows)

    # ---- IP1 olcutu (N = 32) ----
    fails = []
    for r in rows:
        if r["N"] != 32:
            continue
        if r["train_acc"] <= 0.5:
            fails.append(f"{r['model']}: egitim dogrulugu {r['train_acc']:.3f} <= 0.5")
        if r["train_loss_first"] is not None and not (r["train_loss_last"] < r["train_loss_first"]):
            fails.append(f"{r['model']}: egitim kaybi dusmedi "
                         f"({r['train_loss_first']:.4f} -> {r['train_loss_last']:.4f})")
    if not all(r["converged"] for r in rows if r["model"] == "k2_lr"):
        fails.append("k2_lr: lbfgs yakinsamadi")

    # ---- Kaba sure tahmini ----
    # Arama: 15 deneme x kat sayisi (N <= 128: 4 kat x 3 tekrar = 12; buyuk N: 4)
    # x olculen adim sayisi. Budama ve daha kucuk dogrulama katlari sureyi kisaltir;
    # bu nedenle tahmin ust sinira yakindir. N = 128 ve 512 icin N = 32 ve 2048'in
    # olcumleri sirasiyla kullanilir.
    n_trials = int(cfg["search"]["n_trials"])
    folds = {32: 12, 128: 12, 512: 4, 2048: 4}
    proxy = {32: 32, 128: 32, 512: 2048, 2048: 2048}
    grad = df[df["model"] != "k2_lr"].set_index(["model", "N"])
    search_sec = final_sec = 0.0
    for name in grad.index.get_level_values(0).unique():
        for n, pn in proxy.items():
            sec = float(grad.loc[(name, pn), "seconds"])
            search_sec += n_trials * folds[n] * sec
            final_sec += len(E1_SEEDS) * sec
    per_model_time = {m: round(float(grad.loc[m]["seconds"].sum()), 1)
                      for m in grad.index.get_level_values(0).unique()}

    out = {
        "seed": seed,
        "default_hparams": DEFAULT_HP,
        "default_C": DEFAULT_C,
        "rules": rules.__dict__,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "rows": rows,
        "ip1_passed": not fails,
        "ip1_failures": fails,
        "estimate_hours_search_upper": round(search_sec / 3600, 2),
        "estimate_hours_final_400": round(final_sec / 3600, 2),
        "curves": curves,
        "note": "pilot_dev F1 degerleri arama yapilmadan, varsayilan ayarlarla; sonuc degildir. Test kumesi kullanilmadi.",
    }
    path = P.results_dir() / "gun3_egitim_pilotu.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    table = {}
    for r in rows:
        steps = "-" if r["steps_run"] is None else f"{r['steps_run']} (en iyi {r['best_step']})"
        table[f"{r['model']} N={r['N']}"] = (
            f"adim={steps} sure={r['seconds']:.1f}sn "
            f"egitim_dogr={r['train_acc']:.3f} pilot_dev_F1={r['dev_f1']:.3f}"
        )
    print_summary(
        "gun3_egitim_pilotu",
        {
            "IP1 (N=32: kayip duser, egitim dogr. > 0.5)": "GECTI" if not fails else "KALDI",
            **({"IP1 sorunlari": "; ".join(fails)} if fails else {}),
            **table,
            "toplam_pilot_suresi_model_basina (sn)": per_model_time,
            "tahmin: 4. gun arama (saat, ust sinir)": out["estimate_hours_search_upper"],
            "tahmin: 6. gun 400 egitim (saat)": out["estimate_hours_final_400"],
            "cpu_is_parcacigi": torch.get_num_threads(),
            "not": "pilot_dev F1 = varsayilan ayarlar, sonuc degil; test kullanilmadi",
            "cikti": str(path),
        },
    )
    if fails:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
