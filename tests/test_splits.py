"""Bolme ve tekrar ayiklama testleri (karar kaydi Bolum 3)."""

import pandas as pd
import pytest

from qam import data as D
from qam import paths as P


def _toy_df(n0=3000, n1=3500):
    rows = [{"post_id": f"p{i:05d}", "text": f"text {i}", "majority": "normal", "label": 0} for i in range(n0)]
    rows += [{"post_id": f"q{i:05d}", "text": f"toxic {i}", "majority": "hatespeech", "label": 1} for i in range(n1)]
    return pd.DataFrame(rows)


def test_majority_label():
    a = lambda *ls: [{"label": l} for l in ls]
    assert D.majority_label(a("normal", "normal", "offensive")) == "normal"
    assert D.majority_label(a("hatespeech", "offensive", "normal")) is None
    assert D.majority_label(a("offensive", "offensive", "offensive")) == "offensive"


def test_dedup_keeps_one_and_drops_conflicts():
    df = pd.DataFrame(
        [
            {"post_id": "a", "text": "Hello  World", "majority": "normal", "label": 0},
            {"post_id": "b", "text": "hello world", "majority": "normal", "label": 0},
            {"post_id": "c", "text": "same text", "majority": "normal", "label": 0},
            {"post_id": "d", "text": "same text", "majority": "offensive", "label": 1},
            {"post_id": "e", "text": "unique", "majority": "normal", "label": 0},
        ]
    )
    out, rep = D.deduplicate(df)
    assert list(out["post_id"]) == ["a", "e"]
    assert rep.n_dropped_duplicates == 1 and rep.n_dropped_conflicts == 2


def test_make_splits_balanced_disjoint_deterministic():
    df = _toy_df()
    s1 = D.make_splits(df)
    s2 = D.make_splits(df.sample(frac=1.0, random_state=3))  # girdi sirasi onemsiz
    assert s1["split"].tolist() == s2.sort_values("post_id")["split"].tolist()
    for name, n in (("test", 1000), ("pilot_dev", 1000)):
        part = s1[s1["split"] == name]
        assert (part["label"] == 0).sum() == n and (part["label"] == 1).sum() == n
    assert s1["post_id"].is_unique


@pytest.mark.skipif(not P.SPLITS_FILE.exists(), reason="bolme dosyasi yok")
def test_repo_split_file():
    s = pd.read_csv(P.SPLITS_FILE, dtype={"post_id": str})
    assert s["post_id"].is_unique
    c = s.groupby(["split", "label"]).size()
    assert c[("test", 0)] == 1000 and c[("test", 1)] == 1000
    assert c[("pilot_dev", 0)] == 1000 and c[("pilot_dev", 1)] == 1000
    pool = s[s["split"] == "pool"]
    assert (pool["label"] == 0).sum() >= 1024 and (pool["label"] == 1).sum() >= 1024
