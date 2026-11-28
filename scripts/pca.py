"""1. gun: havuzda 32 bilesenli PCA ve ortak girdi x_hat.

Girdi : $DATA_ROOT/data/features/cls_768.npy, post_ids.npy, splits/hatexplain_v1.csv
Cikti : $DATA_ROOT/data/features/pca_32.joblib
        $DATA_ROOT/data/features/xhat_32.npy   float64, (n, 32), satirlar ||x|| = 1
        $DATA_ROOT/data/features/pca_meta.json

Karar kaydi Bolum 3: PCA yalnizca havuzda, etiketsiz; merkezli, beyazlatilmamis.
Test ve pilot_dev PCA'ya girmez.
"""

from __future__ import annotations

import argparse
import json

import _common  # noqa: F401
from _common import print_summary

import joblib
import numpy as np
import pandas as pd

from qam import data as D
from qam import paths as P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-name", default="", help="embed.py --out-name ile ayni (test icin)")
    args = ap.parse_args()
    sfx = f"_{args.in_name}" if args.in_name else ""

    fdir = P.features_dir()
    cls = np.load(fdir / f"cls_768{sfx}.npy")
    ids = np.load(fdir / f"post_ids{sfx}.npy")
    splits = pd.read_csv(P.SPLITS_FILE, dtype={"post_id": str})
    splits = splits.iloc[: len(ids)]
    if not np.array_equal(splits["post_id"].to_numpy(dtype=str), ids):
        raise SystemExit("HATA: embedding sirasi bolme dosyasiyla eslesmiyor.")

    pool = splits["split"].to_numpy() == "pool"
    pca = D.fit_pca(cls[pool], D.N_COMPONENTS)
    xhat = D.to_xhat(pca, cls)

    joblib.dump(pca, fdir / f"pca_32{sfx}.joblib")
    np.save(fdir / f"xhat_32{sfx}.npy", xhat)
    evr = pca.explained_variance_ratio_
    meta = {
        "fit_on": "pool",
        "n_fit": int(pool.sum()),
        "whiten": False,
        "explained_variance_ratio_sum": float(evr.sum()),
        "explained_variance_ratio": [float(v) for v in evr],
    }
    (fdir / f"pca_meta{sfx}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    norms = np.linalg.norm(xhat, axis=1)
    raw_norm = np.linalg.norm(pca.transform(cls.astype(np.float64)), axis=1)
    print_summary(
        "pca",
        {
            "havuz_ornek": int(pool.sum()),
            "aciklanan_varyans (32 bilesen)": round(float(evr.sum()), 4),
            "ilk_5_bilesen": [round(float(v), 4) for v in evr[:5]],
            "xhat_norm (min/maks)": (round(float(norms.min()), 6), round(float(norms.max()), 6)),
            "ham_pca_norm_min": round(float(raw_norm.min()), 6),
            "cikti": str(fdir / f"xhat_32{sfx}.npy"),
        },
    )


if __name__ == "__main__":
    main()
