"""Egitim dongusu ve degerlendirme (karar kaydi Bolum 4.4).

Gradyanla egitilen modeller (vqc_amp, k1, v1c, v1b) icin tek ve ortak kural:
  * Adam, weight_decay butun egitilebilir parametrelere, cross-entropy,
    gradyan kirpma max_norm = 1.0, float64, karar esigi argmax.
  * Egitim uzunlugu epoch ile degil guncelleme adimi ile tanimlidir;
    batch = min(64, N), N <= 64'te tam batch.
  * Iki kullanim bicimi vardir:
      1. Dogrulama kumesiyle (CV katlari, pilot): her 50 adimda dogrulama
         kaybi olculur; 10 degerlendirme boyunca iyilesme olmazsa durur;
         en iyi checkpoint geri yuklenir. Durdurma ve checkpoint secimi
         min_steps (500) adimdan once yapilmaz; boylece her kosu en az 500,
         en fazla 3000 adim surer.
      2. Sabit adim sayisiyla (nihai kural): N'in tamaminda, CV katlarinin
         medyan en iyi adim sayisi kadar, erken durdurmasiz.
K2-LR sklearn LogisticRegression ile kendi yakinsama olcutuyle egitilir.

Rastgelelik: baslangic agirliklari ve batch sirasi iki ayri uretecten gelir.
Baslangic uretecinin tohumu (model adi, tohum) ciftine baglidir; batch sirasi
uretecinin tohumu modelden bagimsizdir, yani ayni tohumda butun modeller ayni
batch sirasini gorur.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import TrainingRules, training_rules
from .models import GRADIENT_MODELS, build_model
from .seeds import model_seed


# --------------------------------------------------------------------------
# Tohumlar
# --------------------------------------------------------------------------

def init_seed(model_name: str, seed: int, tag: str = "") -> int:
    """Baslangic agirliklari tohumu. tag: CV kati gibi ek ayrim ('cv_r0_k1')."""
    return model_seed(f"{model_name}|init|{tag}", seed)


def batch_seed(seed: int, tag: str = "") -> int:
    """Batch sirasi tohumu; model adindan bagimsiz."""
    return model_seed(f"batch|{tag}", seed)


# --------------------------------------------------------------------------
# Metrikler
# --------------------------------------------------------------------------

def f1_macro(y: np.ndarray, pred: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0))


def metrics(y: np.ndarray, p1: np.ndarray) -> dict:
    """p1: Toxic olasiligi. Karar esigi argmax (p1 > 0.5)."""
    from sklearn.metrics import accuracy_score, roc_auc_score

    y = np.asarray(y).astype(int)
    p1 = np.clip(np.asarray(p1, dtype=np.float64), 1e-12, 1 - 1e-12)
    pred = (p1 > 0.5).astype(int)
    out = {
        "f1_macro": f1_macro(y, pred),
        "accuracy": float(accuracy_score(y, pred)),
        "log_loss": float(-np.mean(y * np.log(p1) + (1 - y) * np.log(1 - p1))),
    }
    out["auroc"] = float(roc_auc_score(y, p1)) if len(np.unique(y)) == 2 else float("nan")
    return out


# --------------------------------------------------------------------------
# Gradyanla egitim
# --------------------------------------------------------------------------

@dataclass
class TrainResult:
    model_name: str
    hparams: dict
    n_train: int
    batch_size: int
    steps_run: int
    best_step: int | None            # yalnizca dogrulamali kullanimda
    best_val_loss: float | None
    stopped_early: bool
    seconds: float
    curve: list[dict] = field(default_factory=list)   # step, train_loss, val_loss, val_f1

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("curve")
        return d


def _to_tensor(x) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, dtype=np.float64))


@torch.no_grad()
def predict_proba_torch(model: nn.Module, x: np.ndarray | torch.Tensor, chunk: int = 4096) -> np.ndarray:
    """Toxic sinifinin olasiligi (numpy)."""
    model.eval()
    xt = _to_tensor(x)
    out = []
    for i in range(0, len(xt), chunk):
        out.append(torch.softmax(model(xt[i : i + chunk]), dim=1)[:, 1])
    model.train()
    return torch.cat(out).numpy()


@torch.no_grad()
def _loss_on(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    v = F.cross_entropy(model(x), y).item()
    model.train()
    return v


class _BatchStream:
    """Epoch bazli karistirma; her epoch'ta yeni permutasyon. N <= batch ise tam batch."""

    def __init__(self, n: int, batch: int, seed: int):
        self.n, self.batch = n, batch
        self.g = torch.Generator().manual_seed(int(seed))
        self.perm = torch.randperm(n, generator=self.g)
        self.pos = 0

    def next(self) -> torch.Tensor:
        if self.batch >= self.n:
            return torch.arange(self.n)
        if self.pos + self.batch > self.n:
            self.perm = torch.randperm(self.n, generator=self.g)
            self.pos = 0
        idx = self.perm[self.pos : self.pos + self.batch]
        self.pos += self.batch
        return idx


def train_gradient(
    model_name: str,
    hparams: dict,
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    *,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    n_steps: int | None = None,
    tag: str = "",
    rules: TrainingRules | None = None,
    record_train_loss: bool = True,
    step_callback=None,
) -> tuple[nn.Module, TrainResult]:
    """Bir gradyan modelini egitir.

    hparams: {"lr", "weight_decay", "init_scale"}.
    Dogrulamali kullanim: x_val, y_val verilir, n_steps verilmez.
    Sabit adimli kullanim: n_steps verilir, x_val verilmez.
    step_callback(step, val_loss) -> bool: True donerse egitim kesilir
    (Optuna budayicisi icin; 4. gun)."""
    if model_name not in GRADIENT_MODELS:
        raise ValueError(f"{model_name} gradyanla egitilmez")
    with_val = x_val is not None
    if with_val == (n_steps is not None):
        raise ValueError("ya dogrulama kumesi ya da n_steps verilmeli (ikisi birden degil)")
    rules = rules or training_rules()

    t0 = time.time()
    xt, yt = _to_tensor(x_train), torch.as_tensor(np.asarray(y_train), dtype=torch.long)
    n = len(xt)
    if with_val:
        xv, yv = _to_tensor(x_val), torch.as_tensor(np.asarray(y_val), dtype=torch.long)

    g = torch.Generator().manual_seed(init_seed(model_name, seed, tag))
    model = build_model(model_name, float(hparams["init_scale"]), g)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=float(hparams["lr"]),
                           weight_decay=float(hparams["weight_decay"]))
    bs = rules.batch_size(n)
    stream = _BatchStream(n, bs, batch_seed(seed, tag))

    total = n_steps if not with_val else rules.max_steps
    curve: list[dict] = []
    best_loss, best_step, best_state, bad = math.inf, None, None, 0
    stopped_early = False
    step = 0
    for step in range(1, total + 1):
        idx = stream.next()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xt[idx]), yt[idx])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), rules.grad_clip)
        opt.step()

        if step % rules.eval_every != 0:
            continue
        row = {"step": step}
        if record_train_loss:
            row["train_loss"] = _loss_on(model, xt, yt)
        if with_val:
            vl = _loss_on(model, xv, yv)
            row["val_loss"] = vl
            curve.append(row)
            if step_callback is not None and step_callback(step, vl):
                stopped_early = True
                break
            if step < rules.min_steps:
                continue                       # 500. adimdan once secim/durdurma yok
            if vl < best_loss - 1e-12:
                best_loss, best_step, bad = vl, step, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= rules.patience:
                    stopped_early = True
                    break
        else:
            curve.append(row)

    steps_run = step
    if with_val and best_state is not None:
        model.load_state_dict(best_state)
    res = TrainResult(
        model_name=model_name,
        hparams=dict(hparams),
        n_train=n,
        batch_size=bs,
        steps_run=steps_run,
        best_step=best_step,
        best_val_loss=None if best_step is None else float(best_loss),
        stopped_early=stopped_early,
        seconds=round(time.time() - t0, 3),
        curve=curve,
    )
    return model, res


def final_steps_from_cv(best_steps: list[int], rules: TrainingRules | None = None) -> int:
    """Nihai kural: CV katlarinin medyan en iyi adim sayisi, eval_every'nin
    katina yuvarlanir ve [min_steps, max_steps] araligina kirpilir."""
    rules = rules or training_rules()
    med = float(np.median(best_steps))
    k = int(round(med / rules.eval_every)) * rules.eval_every
    return int(min(max(k, rules.min_steps), rules.max_steps))


# --------------------------------------------------------------------------
# K2-LR
# --------------------------------------------------------------------------

K2_LR_MAX_ITER = 10_000


def fit_k2_lr(C: float, x_train: np.ndarray, y_train: np.ndarray):
    """Lojistik regresyon (L2, lbfgs). Deterministiktir; tohum kullanmaz.
    Donus: (model, bilgi sozlugu)."""
    from sklearn.linear_model import LogisticRegression

    t0 = time.time()
    lr = LogisticRegression(C=float(C), solver="lbfgs", max_iter=K2_LR_MAX_ITER, tol=1e-8)
    lr.fit(np.asarray(x_train, dtype=np.float64), np.asarray(y_train).astype(int))
    n_iter = int(np.max(lr.n_iter_))
    info = {"C": float(C), "n_iter": n_iter, "converged": n_iter < K2_LR_MAX_ITER,
            "seconds": round(time.time() - t0, 3)}
    return lr, info


def predict_proba_lr(lr, x: np.ndarray) -> np.ndarray:
    return lr.predict_proba(np.asarray(x, dtype=np.float64))[:, 1]


# --------------------------------------------------------------------------
# Ortak giris
# --------------------------------------------------------------------------

def predict_proba(model, x) -> np.ndarray:
    if isinstance(model, nn.Module):
        return predict_proba_torch(model, x)
    return predict_proba_lr(model, x)
