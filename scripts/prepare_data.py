"""1. gun: HateXplain'i indir, etiketle, tekrarlari ayikla, bol.

Ciktilar:
  splits/hatexplain_v1.csv                (depoda) post_id, label, majority, split
  $DATA_ROOT/data/raw/dataset.json        (Drive) ham veri
  $DATA_ROOT/data/hatexplain_clean.csv    (Drive) post_id, text, label, majority, split

Bolme dosyasi depoda zaten varsa yeniden hesaplanir ve birebir ayni olup
olmadigi kontrol edilir; farkliysa betik hata verir (bolme degistirilmez).

Kullanim:
  python scripts/prepare_data.py
"""

from __future__ import annotations

import argparse
import os
import urllib.request

import _common  # noqa: F401  (src yolunu ekler)
from _common import print_summary

import pandas as pd

from qam import data as D
from qam import paths as P
from qam.seeds import SPLIT_SEED


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None, help="dataset.json yolu (yoksa indirilir)")
    args = ap.parse_args()

    raw_path = args.dataset or (P.raw_dir() / "dataset.json")
    if not os.path.exists(raw_path):
        print(f"indiriliyor: {D.HATEXPLAIN_URL}")
        urllib.request.urlretrieve(D.HATEXPLAIN_URL, raw_path)
    sha = D.file_sha256(raw_path)

    df = D.load_hatexplain(raw_path)
    n_after_majority = len(df)
    df, rep = D.deduplicate(df)
    df = D.make_splits(df)

    split_cols = ["post_id", "label", "majority", "split"]
    new_splits = df[split_cols]

    if P.SPLITS_FILE.exists():
        old = pd.read_csv(P.SPLITS_FILE, dtype={"post_id": str})
        same = old[split_cols].reset_index(drop=True).equals(new_splits.reset_index(drop=True))
        if not same:
            raise SystemExit(
                "HATA: yeniden hesaplanan bolme depodaki splits/hatexplain_v1.csv ile ayni degil. "
                "Bolme degistirilmedi. Ozeti sohbete yapistir."
            )
        split_status = "depodaki dosyayla birebir ayni (dogrulandi)"
    else:
        P.SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
        new_splits.to_csv(P.SPLITS_FILE, index=False)
        split_status = f"yeni olusturuldu: {P.SPLITS_FILE}"

    clean_path = P.data_root() / "data" / "hatexplain_clean.csv"
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    df[["post_id", "text", "post_tokens_json", "label", "majority", "split"]].to_csv(clean_path, index=False)

    counts = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    print(counts)

    print_summary(
        "prepare_data",
        {
            "dataset_sha256": sha,
            "cogunluk_ve_uzunluk_filtresi_sonrasi": n_after_majority,
            "tekrar_gruplari": rep.n_dup_groups,
            "atilan_tekrar": rep.n_dropped_duplicates,
            "atilan_celiskili": rep.n_dropped_conflicts,
            "son_ornek_sayisi": rep.n_out,
            "bolme_tohumu": SPLIT_SEED,
            "test (Normal/Toxic)": tuple(int(v) for v in counts.loc["test"]),
            "pilot_dev (Normal/Toxic)": tuple(int(v) for v in counts.loc["pilot_dev"]),
            "havuz (Normal/Toxic)": tuple(int(v) for v in counts.loc["pool"]),
            "bolme_dosyasi": split_status,
            "temiz_veri": str(clean_path),
        },
    )


if __name__ == "__main__":
    main()
