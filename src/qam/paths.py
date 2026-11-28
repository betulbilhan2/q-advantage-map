"""Dosya yollari. Veri ve sonuclar depoda degil, DATA_ROOT altinda tutulur.

Colab'da DATA_ROOT = /content/drive/MyDrive/Bitirme
Yerelde ornek:  DATA_ROOT=./_local_data
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_root() -> Path:
    root = os.environ.get("DATA_ROOT")
    if not root:
        raise RuntimeError(
            "DATA_ROOT ortam degiskeni tanimli degil. Colab'da: "
            "os.environ['DATA_ROOT'] = '/content/drive/MyDrive/Bitirme'"
        )
    p = Path(root)
    p.mkdir(parents=True, exist_ok=True)
    return p


def raw_dir() -> Path:
    p = data_root() / "data" / "raw"
    p.mkdir(parents=True, exist_ok=True)
    return p


def features_dir() -> Path:
    p = data_root() / "data" / "features"
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir() -> Path:
    p = data_root() / "results"
    p.mkdir(parents=True, exist_ok=True)
    return p


# Bolme dosyasi depoda tutulur (yalnizca post_id, label, majority, split).
SPLITS_FILE = REPO_ROOT / "splits" / "hatexplain_v1.csv"
