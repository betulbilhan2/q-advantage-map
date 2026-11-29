"""Gunluk adim calistirici. Notebook'ta tek hucre: GUN = n; !python scripts/gun.py --gun n

Her gunun adimlari burada tanimlidir; notebook dosyasi degismez.
Bir adim hata verirse calistirma durur ve hangi adimda durdugu yazilir.

Ekrana yazilan her sey ayni anda bir kayit dosyasina da yazilir:
  $DATA_ROOT/logs/gun{n}_{tarih-saat}.log
Kayit dosyasinin basinda hangi kod surumunun (git commit) calistigi yazar.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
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
    3: [
        ("Birim testler (modeller ve egitim dongusu dahil)", [PY, "-m", "pytest", "-q", "tests"]),
        ("Egitim pilotu: IP1 olcutu ve sure olcumu (test kumesi kullanilmaz)", [PY, "scripts/egitim_pilotu.py"]),
    ],
    4: [
        ("Birim testler (arama dahil)", [PY, "-m", "pytest", "-q", "tests"]),
        ("Hiperparametre aramasi (uzun; koparsa yeniden calistir, kaldigi yerden devam eder)", [PY, "scripts/arama.py"]),
        ("Secimin kilitlenmesi (en iyi ayarlar, nihai adim, en iyi rakip)", [PY, "scripts/secim.py"]),
        ("Pilot: 5 tohum, pilot_dev (test kumesi kullanilmaz)", [PY, "scripts/pilot.py"]),
    ],
}


def _git_commit() -> str:
    r = subprocess.run(["git", "log", "-1", "--format=%h %s"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() or "bilinmiyor"


def _open_log(day: int):
    root = os.environ.get("DATA_ROOT")
    if not root:
        return None, None
    log_dir = Path(root) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"gun{day}_{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    return path, open(path, "w", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gun", type=int, required=True)
    ap.add_argument("--adim", type=int, default=None, help="yalnizca bu adim (1'den baslar)")
    args = ap.parse_args()

    if args.gun not in DAYS:
        raise SystemExit(f"{args.gun}. gun icin adim tanimli degil. Tanimli gunler: {sorted(DAYS)}")
    steps = list(enumerate(DAYS[args.gun], start=1))
    if args.adim:
        steps = [steps[args.adim - 1]]

    log_path, log = _open_log(args.gun)

    def out(line: str = "") -> None:
        print(line, flush=True)
        if log:
            log.write(line + "\n")
            log.flush()

    out(f"##### {args.gun}. GUN: {len(steps)} adim #####")
    out(f"kod surumu: {_git_commit()}")
    out(f"baslangic: {dt.datetime.now().isoformat(timespec='seconds')}")
    for i, (desc, cmd) in steps:
        out(f"\n----- Adim {i}: {desc} -----")
        t0 = time.time()
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        for line in proc.stdout:
            out(line.rstrip("\n"))
        rc = proc.wait()
        if rc != 0:
            out(f"\n!!!!! Adim {i} ({desc}) HATA verdi (kod {rc}). Yukaridaki hata metnini sohbete yapistir.")
            if log:
                out(f"kayit dosyasi: {log_path}")
                log.close()
            raise SystemExit(rc)
        out(f"----- Adim {i} tamam ({time.time() - t0:.0f} sn) -----")
    out(f"\n##### {args.gun}. GUN TAMAM. Yukaridaki OZET bloklarini sohbete yapistir. #####")
    if log:
        out(f"kayit dosyasi: {log_path}")
        log.close()


if __name__ == "__main__":
    main()
