"""4. gun, adim 2: hiperparametre aramasi (5 model x 4 N = 20 kosul x 15 deneme).

Kaldigi yerden devam eder: Colab koparsa ayni gunu yeniden calistir;
biten denemeler atlanir. Test kumesi ve pilot_dev kullanilmaz.

Girdi : $DATA_ROOT/data/features/xhat_32.npy, splits/hatexplain_v1.csv
Cikti : $DATA_ROOT/search/hatexplain_e1_<model>_N<n>.jsonl (deneme basina bir satir)

Ornek: python scripts/arama.py                 # hepsi
       python scripts/arama.py --model k1 --n 32
"""

from __future__ import annotations

import argparse
import time

import _common  # noqa: F401
from _common import print_summary

from qam import paths as P
from qam.config import load_config
from qam.data import load_features
from qam.search import best_trial, cv_plan, fold_seconds, run_search, study_name
from qam.seeds import SEARCH_SEED

# Ucuz modeller once: baglanti koparsa bile cogu kosul bitmis olur.
ORDER = ("k2_lr", "k1", "v1c", "v1b", "vqc_amp")


def search_dir():
    p = P.data_root() / "search"
    p.mkdir(parents=True, exist_ok=True)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, choices=ORDER)
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    n_levels = [int(v) for v in cfg["n_levels"]]
    n_trials = int(cfg["search"]["n_trials"])
    feats = load_features()

    t_all = time.time()
    summary = {}
    for model in ORDER:
        if args.model and model != args.model:
            continue
        for n in n_levels:
            if args.n and n != args.n:
                continue
            idx = feats.train_subset(n, SEARCH_SEED)
            x, y = feats.xhat[idx], feats.y[idx]
            k, r = cv_plan(n)
            log = search_dir() / f"{study_name(model, n)}.jsonl"
            print(f"\n>> {model} N={n}: {k} kat x {r} tekrar, {n_trials} deneme", flush=True)
            t0 = time.time()
            recs = run_search(model, n, x, y, log, printer=lambda s: print(s, flush=True))
            bt = best_trial(recs)
            n_pruned = sum(r_["state"] == "PRUNED" for r_ in recs)
            ps = " ".join(f"{a}={b:.3g}" for a, b in bt["params"].items())
            summary[f"{model} N={n}"] = (f"en_iyi_CV_F1={bt['value']:.4f} (deneme {bt['number'] + 1}) "
                                         f"{ps} | budanan={n_pruned} | kat_suresi={fold_seconds(recs) / 60:.1f} dk")
            print(f"<< {model} N={n} tamam ({time.time() - t0:.0f} sn bu oturumda)", flush=True)

    print_summary("gun4_arama", {
        **summary,
        "bu_oturumdaki_sure (dk)": round((time.time() - t_all) / 60, 1),
        "kayitlar": str(search_dir()),
    })


if __name__ == "__main__":
    main()
