"""configs/hatexplain_e1.yaml dosyasini okur (karar kaydinin makine tarafindan okunan hali)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import yaml

from .paths import REPO_ROOT

CONFIG_FILE = REPO_ROOT / "configs" / "hatexplain_e1.yaml"


@lru_cache(maxsize=1)
def load_config() -> dict:
    return yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class TrainingRules:
    """Butun gradyanla egitilen modellere aynen uygulanan egitim kurallari
    (karar kaydi Bolum 4.4)."""

    grad_clip: float = 1.0
    max_batch: int = 64          # batch = min(64, N)
    min_steps: int = 500
    max_steps: int = 3000
    eval_every: int = 50
    patience: int = 10           # degerlendirme sayisi

    def batch_size(self, n: int) -> int:
        return min(self.max_batch, int(n))


def training_rules() -> TrainingRules:
    t = load_config()["training"]
    assert t["optimizer"] == "adam" and t["loss"] == "cross_entropy" and t["dtype"] == "float64"
    assert t["batch_size"] == "min(64, N)"
    return TrainingRules(
        grad_clip=float(t["grad_clip"]),
        max_batch=64,
        min_steps=int(t["min_steps"]),
        max_steps=int(t["max_steps"]),
        eval_every=int(t["eval_every"]),
        patience=int(t["patience"]),
    )
