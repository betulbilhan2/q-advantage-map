"""Hiperparametre aramasi (karar kaydi Bolum 4.4; config: search, cv).

Her kosul (model x N) icin bir kez:
  * Alt kume: havuzdan SEARCH_SEED (0) ile cekilen ic ice N ornek.
  * Katlar: tabakali, tekrarli k-katli CV (N <= 128: 4 kat x 3 tekrar,
    buyuk N: 4 kat x 1 tekrar), random_state = SEARCH_SEED. Butun modeller ve
    butun denemeler ayni katlari gorur.
  * Her katta model, dogrulama katiyla erken durdurularak egitilir
    (train.train_gradient); katin F1-Macro'su olculur.
  * Amac: kat-disi F1-Macro'larin ortalamasi (en buyuk).
  * Optuna: TPE (ilk 10 deneme rastgele), MedianPruner(n_startup_trials=5);
    ara deger her kattan sonra o ana kadarki ortalama F1'dir.
  * 15 deneme; esit butce: butun modellerde ayni sayi, ayni budama kurali.
Test kumesi ve pilot_dev bu asamada hic kullanilmaz.

Kaldigi yerden devam: her biten deneme $DATA_ROOT/search/<kosul>.jsonl
dosyasina bir satir olarak yazilir. Colab baglantisi koparsa ayni komut
yeniden calistirilir; kayitli denemeler Optuna calismasina geri eklenir ve
arama eksik denemelerden devam eder. TPE ureteci, o ana kadar biten deneme
sayisina bagli bir tohumla baslatilir; kesintisiz bir calistirma tamamen
yeniden uretilebilirdir, kesintili calistirma ise kesinti noktasina baglidir
(kesinti noktalari kayit dosyasinda gorulur).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import TrainingRules, load_config, training_rules
from .models import GRADIENT_MODELS
from .seeds import SEARCH_SEED, model_seed
from .train import f1_macro, fit_k2_lr, predict_proba, train_gradient


# --------------------------------------------------------------------------
# Katlar ve arama uzayi
# --------------------------------------------------------------------------

def cv_plan(n: int) -> tuple[int, int]:
    """(kat, tekrar) sayisi."""
    cv = load_config()["cv"]
    if n <= cv["small_n"]["max_n"]:
        return int(cv["small_n"]["folds"]), int(cv["small_n"]["repeats"])
    return int(cv["large_n"]["folds"]), int(cv["large_n"]["repeats"])


@dataclass(frozen=True)
class Fold:
    repeat: int
    fold: int
    train: np.ndarray        # alt kume icindeki konumlar
    val: np.ndarray

    @property
    def tag(self) -> str:
        return f"cv_r{self.repeat}_k{self.fold}"


def cv_folds(y: np.ndarray, n_folds: int, n_repeats: int, seed: int = SEARCH_SEED) -> list[Fold]:
    from sklearn.model_selection import RepeatedStratifiedKFold

    rskf = RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=seed)
    out = []
    for i, (tr, va) in enumerate(rskf.split(np.zeros(len(y)), y)):
        out.append(Fold(i // n_folds, i % n_folds, tr, va))
    return out


def distributions(model_name: str) -> dict:
    from optuna.distributions import FloatDistribution

    s = load_config()["search"]
    space = s["space_k2_lr"] if model_name == "k2_lr" else s["space_gradient"]
    out = {}
    for k, (lo, hi, kind) in space.items():
        assert kind == "log"
        out[k] = FloatDistribution(float(lo), float(hi), log=True)
    return out


# --------------------------------------------------------------------------
# Tek denemenin degerlendirilmesi
# --------------------------------------------------------------------------

class Pruned(Exception):
    def __init__(self, folds: list[dict]):
        self.folds = folds


def evaluate_params(
    model_name: str,
    params: dict,
    x: np.ndarray,
    y: np.ndarray,
    folds: list[Fold],
    *,
    rules: TrainingRules | None = None,
    report=None,
) -> list[dict]:
    """Bir hiperparametre setini butun katlarda degerlendirir.

    report(fold_index, running_mean_f1) -> bool: True donerse deneme budanir
    (Pruned istisnasi, o ana kadarki kat kayitlariyla)."""
    rules = rules or training_rules()
    out: list[dict] = []
    for i, f in enumerate(folds):
        xtr, ytr, xva, yva = x[f.train], y[f.train], x[f.val], y[f.val]
        t0 = time.time()
        if model_name == "k2_lr":
            m, info = fit_k2_lr(params["C"], xtr, ytr)
            rec = {"tag": f.tag, "converged": info["converged"]}
        else:
            m, res = train_gradient(model_name, params, xtr, ytr, SEARCH_SEED,
                                    x_val=xva, y_val=yva, tag=f.tag, rules=rules,
                                    record_train_loss=False)
            vals = [(c["step"], c["val_loss"]) for c in res.curve]
            unc_step, unc_loss = min(vals, key=lambda t: t[1])
            rec = {
                "tag": f.tag,
                "steps_run": res.steps_run,
                "best_step": res.best_step,
                "best_val_loss": res.best_val_loss,
                "unconstrained_best_step": unc_step,          # min_steps sinirsiz olsaydi
                "unconstrained_best_val_loss": unc_loss,
                "stopped_early": res.stopped_early,
            }
        p = predict_proba(m, xva)
        rec["f1"] = f1_macro(yva, (p > 0.5).astype(int))
        rec["seconds"] = round(time.time() - t0, 3)
        out.append(rec)
        if report is not None and report(i, float(np.mean([r["f1"] for r in out]))):
            raise Pruned(out)
    return out


# --------------------------------------------------------------------------
# Kaldigi yerden devam eden Optuna calismasi
# --------------------------------------------------------------------------

def study_name(model_name: str, n: int) -> str:
    return f"hatexplain_e1_{model_name}_N{n}"


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    recs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            recs.append(json.loads(line))
    return recs


def run_search(
    model_name: str,
    n: int,
    x: np.ndarray,
    y: np.ndarray,
    log_path: Path,
    *,
    n_trials: int | None = None,
    rules: TrainingRules | None = None,
    max_new_trials: int | None = None,
    printer=print,
) -> list[dict]:
    """model x N kosulunun aramasini calistirir ya da tamamlar. Kayitlari dondurur.

    max_new_trials: bu cagrida en fazla kac yeni deneme (testler icin)."""
    import optuna
    from optuna.trial import TrialState, create_trial

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg = load_config()["search"]
    n_trials = int(n_trials or cfg["n_trials"])
    n_startup = int(cfg["pruner"]["median"]["n_startup_trials"])
    dists = distributions(model_name)
    k, r = cv_plan(n)
    folds = cv_folds(y, k, r)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    done = read_log(log_path)
    n_done0 = len(done)
    sampler = optuna.samplers.TPESampler(seed=model_seed(f"tpe|{study_name(model_name, n)}|{n_done0}", SEARCH_SEED))
    study = optuna.create_study(direction="maximize", sampler=sampler,
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=n_startup))
    for rec in done:
        state = TrialState.COMPLETE if rec["state"] == "COMPLETE" else TrialState.PRUNED
        study.add_trial(create_trial(
            params=rec["params"], distributions=dists,
            value=rec["value"] if state == TrialState.COMPLETE else None,
            intermediate_values={int(i): v for i, v in rec["intermediate"].items()},
            state=state,
        ))

    new = 0
    while len(done) < n_trials and (max_new_trials is None or new < max_new_trials):
        trial = study.ask(dists)
        params = dict(trial.params)
        inter: dict[int, float] = {}

        def report(i, v):
            inter[i] = v
            trial.report(v, i)
            return trial.should_prune()

        t0 = time.time()
        try:
            fold_recs = evaluate_params(model_name, params, x, y, folds, rules=rules, report=report)
            value = float(np.mean([f["f1"] for f in fold_recs]))
            study.tell(trial, value)
            state = "COMPLETE"
        except Pruned as e:
            fold_recs, value = e.folds, None
            study.tell(trial, state=TrialState.PRUNED)
            state = "PRUNED"
        rec = {
            "number": len(done),
            "session_start_trials": n_done0,
            "state": state,
            "params": params,
            "value": value,
            "intermediate": {str(i): v for i, v in inter.items()},
            "folds": fold_recs,
            "seconds": round(time.time() - t0, 2),
        }
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
        done.append(rec)
        new += 1
        shown = "budandi" if value is None else f"CV_F1={value:.4f}"
        ps = " ".join(f"{k}={v:.3g}" for k, v in params.items())
        printer(f"  {model_name:8s} N={n:5d} deneme {len(done):2d}/{n_trials}  {shown:16s} "
                f"({len(fold_recs)} kat, {rec['seconds']:.0f} sn)  {ps}")
    return done


# --------------------------------------------------------------------------
# Secim (aramadan sonra)
# --------------------------------------------------------------------------

def best_trial(recs: list[dict]) -> dict:
    comp = [r for r in recs if r["state"] == "COMPLETE"]
    if not comp:
        raise RuntimeError("tamamlanmis deneme yok")
    # esitlikte daha erken deneme (deterministik)
    return max(comp, key=lambda r: (r["value"], -r["number"]))


def min_steps_diagnostics(trial: dict, rules: TrainingRules | None = None) -> dict:
    """Dun sabitlenen izleme kurali (config: training.min_steps_check)."""
    rules = rules or training_rules()
    chk = load_config()["training"]["min_steps_check"]
    folds = trial["folds"]
    if "best_step" not in folds[0]:
        return {"applicable": False}
    at_min = [f["best_step"] == rules.min_steps for f in folds]
    gaps = [f["best_val_loss"] - f["unconstrained_best_val_loss"] for f in folds]
    frac = float(np.mean(at_min))
    gap = float(np.mean(gaps))
    return {
        "applicable": True,
        "frac_at_min": frac,
        "mean_loss_gap": gap,
        "median_unconstrained_best_step": float(np.median([f["unconstrained_best_step"] for f in folds])),
        "flag": bool(frac > float(chk["frac_at_min"]) and gap > float(chk["loss_gap"])),
    }


def fold_seconds(recs: list[dict]) -> float:
    return float(sum(f["seconds"] for r in recs for f in r["folds"]))


def is_finite(v) -> bool:
    return v is not None and math.isfinite(v)
