"""Tohum araliklari ve rastgele sayi ureteclerinin tek kaynagi.

Karar kaydi, Bolum 6. Bu degerler OSF on kaydinda sabittir; degistirmek
icin karar kaydinin degisiklik gunlugune tarihli kayit gerekir.
"""

from __future__ import annotations

import hashlib

import numpy as np

SPLIT_SEED = 2026            # veri bolme (test / pilot_dev / havuz)
SEARCH_SEED = 0              # hiperparametre aramasi: alt kume + Optuna ornekleyici
PILOT_SEEDS = tuple(range(9000, 9005))   # pilot (5 tohum)
E1_SEEDS = tuple(range(1000, 1020))      # E1 nihai kosular (20 tohum)
E2E3_SEEDS = tuple(range(2000, 2020))    # TUBITAK donemi E2/E3 (bitirmede kullanilmaz)
BOOTSTRAP_SEED = 12345

# Alt kume ureteci ile model ureteci farkli akislardan gelir.
_SUBSET_STREAM = 7


def subset_rng(seed: int) -> np.random.Generator:
    """Bir tohum icin alt kume ureteci. Modelden bagimsizdir:
    ayni tohumda butun modeller ayni alt kumeyi gorur."""
    return np.random.default_rng([int(seed), _SUBSET_STREAM])


def model_seed(model_name: str, seed: int) -> int:
    """(model adi, tohum) ciftinden sabit bir 31 bitlik tohum.

    Python'un hash() fonksiyonu oturumdan oturuma degistigi icin
    SHA-256 kullanilir; boylece Colab'da ve yerelde ayni deger cikar."""
    h = hashlib.sha256(f"{model_name}|{int(seed)}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF
