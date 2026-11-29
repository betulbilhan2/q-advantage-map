"""4. gun: arama, secim ve pilot istatistikleri testleri."""

import json

import numpy as np
import pytest

from qam.config import TrainingRules, load_config
from qam.search import (
    Pruned,
    best_trial,
    cv_folds,
    cv_plan,
    distributions,
    evaluate_params,
    min_steps_diagnostics,
    read_log,
    run_search,
)
from qam.stats import bootstrap_se, f1_macro_counts, seeds_needed_tost

FAST = TrainingRules(min_steps=40, max_steps=120, eval_every=20, patience=2)


def _toy(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 32))
    x[:, 0] += np.repeat([-1.0, 1.0], n // 2)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x, np.repeat([0, 1], n // 2)


def test_cv_plan_from_config():
    assert cv_plan(32) == (4, 3) and cv_plan(128) == (4, 3)
    assert cv_plan(512) == (4, 1) and cv_plan(2048) == (4, 1)


def test_cv_folds_stratified_complete_deterministic():
    _, y = _toy(32, 0)
    folds = cv_folds(y, 4, 3)
    assert len(folds) == 12
    for r in range(3):
        vals = np.concatenate([f.val for f in folds if f.repeat == r])
        assert sorted(vals) == list(range(32))          # her ornek tekrar basina bir kez dogrulamada
    for f in folds:
        assert (y[f.val] == 1).sum() == 4 and (y[f.val] == 0).sum() == 4
        assert not set(f.train) & set(f.val)
    again = cv_folds(y, 4, 3)
    assert all(np.array_equal(a.val, b.val) for a, b in zip(folds, again))
    assert len({f.tag for f in folds}) == 12


def test_search_space_matches_config():
    s = load_config()["search"]
    d = distributions("vqc_amp")
    assert set(d) == {"lr", "weight_decay", "init_scale"}
    assert (d["lr"].low, d["lr"].high, d["lr"].log) == (1e-4, 1e-1, True)
    assert set(distributions("k2_lr")) == {"C"}
    assert distributions("k1") == distributions("v1b")              # ortak ve esit arama uzayi
    assert int(s["n_trials"]) == 15


def test_evaluate_params_records_min_steps_info_and_prunes():
    x, y = _toy(32, 1)
    folds = cv_folds(y, 4, 1)
    hp = {"lr": 0.02, "weight_decay": 1e-5, "init_scale": 0.3}
    recs = evaluate_params("k1", hp, x, y, folds, rules=FAST)
    assert len(recs) == 4
    for r in recs:
        assert r["best_step"] >= FAST.min_steps
        assert r["unconstrained_best_val_loss"] <= r["best_val_loss"] + 1e-12
        assert 0.0 <= r["f1"] <= 1.0
    with pytest.raises(Pruned) as e:
        evaluate_params("k1", hp, x, y, folds, rules=FAST, report=lambda i, v: i == 1)
    assert len(e.value.folds) == 2


def test_run_search_resumes_where_it_left(tmp_path):
    x, y = _toy(32, 2)
    log = tmp_path / "s.jsonl"
    a = run_search("k1", 32, x, y, log, n_trials=4, rules=FAST, max_new_trials=2, printer=lambda s: None)
    assert len(a) == 2 and len(read_log(log)) == 2
    b = run_search("k1", 32, x, y, log, n_trials=4, rules=FAST, printer=lambda s: None)
    assert [r["number"] for r in b] == [0, 1, 2, 3]
    assert b[2]["session_start_trials"] == 2
    c = run_search("k1", 32, x, y, log, n_trials=4, rules=FAST, printer=lambda s: None)
    assert len(c) == 4                                    # bitmis kosul yeniden calismaz
    for r in c:
        if r["state"] == "COMPLETE":
            assert r["value"] == pytest.approx(np.mean([f["f1"] for f in r["folds"]]))


def test_run_search_k2_lr(tmp_path):
    x, y = _toy(128, 3)
    recs = run_search("k2_lr", 128, x, y, tmp_path / "k2.jsonl", n_trials=3, printer=lambda s: None)
    assert len(recs) == 3 and all("C" in r["params"] for r in recs)
    assert best_trial(recs)["value"] > 0.6


def test_uninterrupted_search_is_reproducible(tmp_path):
    x, y = _toy(32, 4)
    a = run_search("v1c", 32, x, y, tmp_path / "a.jsonl", n_trials=3, rules=FAST, printer=lambda s: None)
    b = run_search("v1c", 32, x, y, tmp_path / "b.jsonl", n_trials=3, rules=FAST, printer=lambda s: None)
    assert [r["params"] for r in a] == [r["params"] for r in b]
    assert [r["value"] for r in a] == [r["value"] for r in b]


def _trial(steps, losses, unc_losses, number=0, value=0.7):
    return {"number": number, "state": "COMPLETE", "value": value,
            "folds": [{"best_step": s, "best_val_loss": l, "unconstrained_best_step": 100,
                       "unconstrained_best_val_loss": u} for s, l, u in zip(steps, losses, unc_losses)]}


def test_min_steps_flag_rule():
    r = TrainingRules()
    flagged = _trial([500, 500, 500, 800], [0.70, 0.70, 0.70, 0.6], [0.66, 0.67, 0.68, 0.6])
    d = min_steps_diagnostics(flagged, r)
    assert d["frac_at_min"] == 0.75 and d["mean_loss_gap"] == pytest.approx(0.0225) and d["flag"]
    small_gap = _trial([500, 500, 500, 800], [0.70] * 4, [0.699] * 4)
    assert not min_steps_diagnostics(small_gap, r)["flag"]
    few_at_min = _trial([500, 900, 900, 800], [0.70] * 4, [0.60] * 4)
    assert not min_steps_diagnostics(few_at_min, r)["flag"]


def test_best_trial_ignores_pruned_and_breaks_ties_early():
    recs = [_trial([500], [0.1], [0.1], number=0, value=0.7),
            {"number": 1, "state": "PRUNED", "value": None, "folds": []},
            _trial([500], [0.1], [0.1], number=2, value=0.7)]
    assert best_trial(recs)["number"] == 0


def test_f1_counts_matches_sklearn_and_bootstrap_se():
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    pred = np.where(rng.random(2000) < 0.7, y, 1 - y)
    assert f1_macro_counts(y, pred) == pytest.approx(f1_score(y, pred, average="macro"))
    se = bootstrap_se(y, pred, 2000, 1)
    assert 0.005 < se < 0.015                              # 2000 ornekte ~0.010


def test_seeds_needed_matches_proposal():
    """Teklif: esli fark sd ~ 0.031, epsilon = 0.02 -> ~20 tohum."""
    assert seeds_needed_tost(0.031, 0.02) == 21
    assert seeds_needed_tost(0.0, 0.02) is None
