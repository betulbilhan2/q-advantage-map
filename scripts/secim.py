"""4. gun, adim 3: secimin kilitlenmesi.

Aramadan (yalnizca CV skorlari) su kararlar cikarilir ve secim.json'a yazilir:
  * her model x N icin en iyi hiperparametreler,
  * gradyan modelleri icin nihai adim sayisi: en iyi denemenin CV katlarindaki
    en iyi adimlarin medyani (eval_every'ye yuvarlanir, [min_steps, max_steps]),
  * her N icin en iyi butce-esit rakip (k1, k2_lr, v1c icinden en yuksek CV F1),
  * min_steps izleme kurali (config: training.min_steps_check).

Kilit: secim.json bir kez yazilir. Dosya varsa yeniden hesaplanan secimle
karsilastirilir; farkliysa betik durur (test tahminlerinden once kilitlenen
secim sessizce degismesin diye). Bilincli yeniden secim: --yeniden.

Cikti: $DATA_ROOT/results/secim.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess

import _common  # noqa: F401
from _common import ROOT, print_summary

from qam import paths as P
from qam.config import load_config, training_rules
from qam.models import ALL_MODELS, head_param_count
from qam.search import best_trial, min_steps_diagnostics, read_log, study_name
from qam.train import final_steps_from_cv


def _commit() -> str:
    r = subprocess.run(["git", "log", "-1", "--format=%h"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() or "bilinmiyor"


def build_selection() -> dict:
    cfg = load_config()
    rules = training_rules()
    n_trials = int(cfg["search"]["n_trials"])
    sdir = P.data_root() / "search"
    sel = {"conditions": {}, "best_rival": {}, "min_steps_flags": []}
    missing = []
    for n in [int(v) for v in cfg["n_levels"]]:
        for model in ALL_MODELS:
            recs = read_log(sdir / f"{study_name(model, n)}.jsonl")
            if len(recs) < n_trials:
                missing.append(f"{model} N={n} ({len(recs)}/{n_trials})")
                continue
            bt = best_trial(recs[:n_trials])
            c = {
                "model": model, "N": n, "head_params": head_param_count(model),
                "params": bt["params"], "cv_f1": bt["value"], "trial": bt["number"],
                "n_complete": sum(r["state"] == "COMPLETE" for r in recs[:n_trials]),
                "n_pruned": sum(r["state"] == "PRUNED" for r in recs[:n_trials]),
            }
            if model != "k2_lr":
                steps = [f["best_step"] for f in bt["folds"]]
                c["cv_best_steps"] = steps
                c["final_steps"] = final_steps_from_cv(steps, rules)
                c["min_steps_check"] = min_steps_diagnostics(bt, rules)
                if c["min_steps_check"]["flag"]:
                    sel["min_steps_flags"].append(f"{model} N={n}")
            sel["conditions"][f"{model}|{n}"] = c
        rivals = [sel["conditions"].get(f"{m}|{n}") for m in cfg["budget_equal_rivals"]]
        if all(rivals):
            best = max(rivals, key=lambda c: (c["cv_f1"], -cfg["budget_equal_rivals"].index(c["model"])))
            sel["best_rival"][str(n)] = best["model"]
    if missing:
        raise SystemExit("HATA: arama tamamlanmamis kosullar var: " + ", ".join(missing)
                         + "\nOnce 2. adimi (arama) bitir.")
    return sel


def digest(sel: dict) -> str:
    return hashlib.sha256(json.dumps(sel, sort_keys=True).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yeniden", action="store_true", help="kilitli secimi bilincli olarak yeniden yaz")
    args = ap.parse_args()

    sel = build_selection()
    h = digest(sel)
    path = P.results_dir() / "secim.json"
    if path.exists() and not args.yeniden:
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["sha256"] != h:
            raise SystemExit("HATA: kilitli secim.json, yeniden hesaplanan secimden farkli. "
                             "Bilincli bir degisiklikse: python scripts/secim.py --yeniden "
                             "(ve karar kaydina not dus).")
        status = f"kilit dogrulandi (ilk yazim {old['locked_at']})"
    else:
        out = {"selection": sel, "sha256": h, "locked_at": dt.datetime.now().isoformat(timespec="seconds"),
               "code_commit": _commit(), "rule": "en iyi rakip ve ayarlar yalnizca CV skoruyla; test kullanilmadi"}
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        status = "yazildi ve kilitlendi"

    items = {"secim": status, "sha256": h[:16]}
    for n, m in sel["best_rival"].items():
        items[f"en_iyi_butce_esit_rakip N={n}"] = f"{m} (CV_F1={sel['conditions'][f'{m}|{n}']['cv_f1']:.4f})"
    for key, c in sel["conditions"].items():
        ps = " ".join(f"{a}={b:.3g}" for a, b in c["params"].items())
        line = f"CV_F1={c['cv_f1']:.4f} {ps}"
        if "final_steps" in c:
            ms = c["min_steps_check"]
            line += (f" | nihai_adim={c['final_steps']} | 500'de_kalan_kat={ms['frac_at_min']:.2f}"
                     f" kayip_farki={ms['mean_loss_gap']:.4f}")
        items[key.replace("|", " N=")] = line
    items["min_steps_izleme_bayragi"] = ", ".join(sel["min_steps_flags"]) or "yok (sinir sonuclari etkilemiyor)"
    items["cikti"] = str(path)
    print_summary("gun4_secim", items)


if __name__ == "__main__":
    main()
