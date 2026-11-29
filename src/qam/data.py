"""Veri hazirlama: etiketleme, tekrar ayiklama, bolme, ic ice alt kumeler, PCA.

Karar kaydi, Bolum 3.
"""

from __future__ import annotations

import collections
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .seeds import SPLIT_SEED, subset_rng

HATEXPLAIN_URL = (
    "https://raw.githubusercontent.com/hate-alert/HateXplain/master/Data/dataset.json"
)

TOXIC_LABELS = {"hatespeech", "offensive"}
N_TEST_PER_CLASS = 1000
N_PILOT_PER_CLASS = 1000
N_LEVELS = (32, 128, 512, 2048)
N_COMPONENTS = 32


# --------------------------------------------------------------------------
# Metin
# --------------------------------------------------------------------------

def join_tokens(tokens: list[str]) -> str:
    return " ".join(tokens)


def dedup_key(text: str) -> str:
    """Tekrar ayiklama anahtari: kucuk harf + bosluk normalizasyonu."""
    return " ".join(text.lower().split())


MIN_TOKENS_EXCLUSIVE = 2  # on calisma (02 notebook): len(post_tokens) > 2


# Embedding girdisi: on calismanin 02 notebook'uyla birebir ayni sekilde,
# ham post_tokens listesi tokenizer'a is_split_into_words=True ile verilir.
# On calismadaki clean_text fonksiyonu yalnizca "text" alanini degistiriyordu
# ve tokenizer'a giden girdiyi etkilemiyordu; bu yuzden burada uygulanmaz.


# --------------------------------------------------------------------------
# Etiketleme ve tekrar ayiklama
# --------------------------------------------------------------------------

def majority_label(annotators: list[dict]) -> str | None:
    """3 etiketleyicinin cogunluk oyu; cogunluk yoksa None."""
    labels = [a["label"] for a in annotators]
    top, count = collections.Counter(labels).most_common(1)[0]
    return top if count >= 2 else None


def load_hatexplain(path: str | Path) -> pd.DataFrame:
    """dataset.json -> post_id, text, post_tokens_json, majority, label (Toxic=1, Normal=0).

    Cogunluk olusmayan gonderiler ve en fazla 2 token iceren gonderiler
    (on calismayla ayni filtre) atilir."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for pid, item in raw.items():
        maj = majority_label(item["annotators"])
        if maj is None:
            continue
        if len(item["post_tokens"]) <= MIN_TOKENS_EXCLUSIVE:
            continue
        rows.append(
            {
                "post_id": pid,
                "text": join_tokens(item["post_tokens"]),
                "post_tokens_json": json.dumps(item["post_tokens"], ensure_ascii=False),
                "majority": maj,
                "label": int(maj in TOXIC_LABELS),
            }
        )
    df = pd.DataFrame(rows).sort_values("post_id").reset_index(drop=True)
    return df


@dataclass
class DedupReport:
    n_in: int
    n_dup_groups: int
    n_dropped_duplicates: int
    n_dropped_conflicts: int
    n_out: int


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, DedupReport]:
    """Ayni metnin yalnizca biri tutulur (en kucuk post_id).
    Ayni metin farkli etiket tasiyorsa grubun tamami atilir."""
    key = df["text"].map(dedup_key)
    groups = df.groupby(key, sort=False)
    keep_idx, n_dup_groups, n_dup, n_conf = [], 0, 0, 0
    for _, g in groups:
        if len(g) == 1:
            keep_idx.append(g.index[0])
            continue
        n_dup_groups += 1
        if g["label"].nunique() > 1:
            n_conf += len(g)
            continue
        first = g.sort_values("post_id").index[0]
        keep_idx.append(first)
        n_dup += len(g) - 1
    out = df.loc[sorted(keep_idx)].sort_values("post_id").reset_index(drop=True)
    rep = DedupReport(len(df), n_dup_groups, n_dup, n_conf, len(out))
    return out, rep


# --------------------------------------------------------------------------
# Bolme
# --------------------------------------------------------------------------

def make_splits(
    df: pd.DataFrame,
    n_test_per_class: int = N_TEST_PER_CLASS,
    n_pilot_per_class: int = N_PILOT_PER_CLASS,
    seed: int = SPLIT_SEED,
) -> pd.DataFrame:
    """Tabakali bolme: her siniftan n_test test, n_pilot pilot_dev, kalani havuz.

    Girdi post_id'ye gore siralanir; boylece sonuc yalnizca veriye ve
    tohuma baglidir."""
    df = df.sort_values("post_id").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    split = np.full(len(df), "pool", dtype=object)
    for c in (0, 1):
        idx = np.flatnonzero(df["label"].to_numpy() == c)
        need = n_test_per_class + n_pilot_per_class
        if len(idx) < need:
            raise ValueError(f"sinif {c}: {len(idx)} ornek var, {need} gerekiyor")
        perm = rng.permutation(idx)
        split[perm[:n_test_per_class]] = "test"
        split[perm[n_test_per_class:need]] = "pilot_dev"
    out = df.copy()
    out["split"] = split
    return out


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Ic ice alt kumeler
# --------------------------------------------------------------------------

def nested_subset(pool_labels: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Havuz icinden, her siniftan n/2 ornekli alt kume (havuz indeksleri).

    Her sinifin indeksleri tohuma gore bir kez karistirilir ve ilk n/2'si
    alinir. Karistirma n'den bagimsiz oldugu icin alt kumeler kendiliginden
    ic icedir: 32 c 128 c 512 c 2048."""
    if n % 2:
        raise ValueError("n cift olmali")
    pool_labels = np.asarray(pool_labels)
    rng = subset_rng(seed)
    chosen = []
    for c in (0, 1):
        idx = np.flatnonzero(pool_labels == c)
        perm = rng.permutation(idx)          # n'den bagimsiz
        if len(perm) < n // 2:
            raise ValueError(f"sinif {c}: havuzda {len(perm)} ornek, {n//2} gerekiyor")
        chosen.append(perm[: n // 2])
    return np.sort(np.concatenate(chosen))


# --------------------------------------------------------------------------
# PCA ve ortak girdi
# --------------------------------------------------------------------------

def fit_pca(x_pool: np.ndarray, n_components: int = N_COMPONENTS):
    """Havuzda merkezli, beyazlatilmamis PCA (karar kaydi Bolum 3)."""
    from sklearn.decomposition import PCA

    pca = PCA(n_components=n_components, whiten=False, svd_solver="full")
    pca.fit(np.asarray(x_pool, dtype=np.float64))
    return pca


def l2_normalize(z: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    return z / np.maximum(norm, eps)


def to_xhat(pca, x: np.ndarray) -> np.ndarray:
    """x_hat = PCA(z) / ||PCA(z)||, float64."""
    return l2_normalize(pca.transform(np.asarray(x, dtype=np.float64)))


# --------------------------------------------------------------------------
# Hazir ozelliklerin yuklenmesi (3. gunden itibaren butun betikler)
# --------------------------------------------------------------------------

@dataclass
class Features:
    xhat: np.ndarray        # (n, 32) float64, satirlar birim normlu
    y: np.ndarray           # (n,) int, Toxic = 1
    split: np.ndarray       # (n,) "pool" / "pilot_dev" / "test"

    def idx(self, name: str) -> np.ndarray:
        return np.flatnonzero(self.split == name)

    def train_subset(self, n: int, seed: int) -> np.ndarray:
        """Havuzdan N ornekli ic ice alt kume (satir indeksleri)."""
        pool = self.idx("pool")
        return pool[nested_subset(self.y[pool], n, seed)]


def load_features() -> Features:
    from . import paths as P

    xhat = np.load(P.features_dir() / "xhat_32.npy")
    splits = pd.read_csv(P.SPLITS_FILE, dtype={"post_id": str})
    if len(splits) != len(xhat):
        raise RuntimeError(f"xhat ({len(xhat)}) ve bolme dosyasi ({len(splits)}) uzunlugu farkli")
    return Features(xhat=xhat, y=splits["label"].to_numpy().astype(int),
                    split=splits["split"].to_numpy().astype(str))
