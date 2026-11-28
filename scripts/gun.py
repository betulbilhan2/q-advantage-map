"""Gunluk adim calistirici. Notebook'ta tek hucre: GUN = n; !python scripts/gun.py --gun n

Her gunun adimlari burada tanimlidir; notebook dosyasi degismez.
Bir adim hata verirse calistirma durur ve hangi adimda durdugu yazilir.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# Her adim: (aciklama, komut listesi)
DAYS: dict[int, list[tuple[str, list[str]]]] = {
    1: [
        ("Veri hazirlama", [PY, "scripts/prepare_data.py"]),
        ("Embedding (GPU onerilir)", [PY, "scripts/embed.py"]),
        ("PCA", [PY, "scripts/pca.py"]),
    ],
    2: [
        ("Birim testler (KT1 dahil)", [PY, "-m", "pytest", "-q", "tests"]),
        ("KT1 raporu (gercek x_hat)", [PY, "scripts/kt1.py"]),
        ("Embedding model surumunu kaydet", [PY, "scripts/record_model_revision.py"]),
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gun", type=int, required=True)
    ap.add_argument("--adim", type=int, default=None, help="yalnizca bu adim (1'den baslar)")
    args = ap.parse_args()

    if args.gun not in DAYS:
        raise SystemExit(f"{args.gun}. gun icin adim tanimli degil. Tanimli gunler: {sorted(DAYS)}")
    steps = DAYS[args.gun]
    if args.adim:
        steps = [steps[args.adim - 1]]

    print(f"##### {args.gun}. GUN: {len(steps)} adim #####")
    for i, (desc, cmd) in enumerate(steps, start=1):
        print(f"\n----- Adim {i}/{len(steps)}: {desc} -----", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            print(f"\n!!!!! Adim {i} ({desc}) HATA verdi (kod {r.returncode}). "
                  f"Yukaridaki hata metnini sohbete yapistir.")
            raise SystemExit(r.returncode)
        print(f"----- Adim {i} tamam ({time.time() - t0:.0f} sn) -----")
    print(f"\n##### {args.gun}. GUN TAMAM. Yukaridaki OZET bloklarini sohbete yapistir. #####")


if __name__ == "__main__":
    main()
