"""Ic ice alt kume testleri: 32 c 128 c 512 c 2048, sinif basina n/2."""

import numpy as np

from qam.data import N_LEVELS, nested_subset


def _labels():
    rng = np.random.default_rng(0)
    return (rng.random(15000) < 0.62).astype(int)


def test_nested_and_balanced():
    y = _labels()
    for seed in (1000, 1001, 1019):
        prev = None
        for n in N_LEVELS:
            idx = nested_subset(y, n, seed)
            assert len(idx) == n and len(np.unique(idx)) == n
            assert (y[idx] == 0).sum() == n // 2 and (y[idx] == 1).sum() == n // 2
            if prev is not None:
                assert set(prev).issubset(set(idx))
            prev = idx


def test_seed_determinism_and_variation():
    y = _labels()
    a = nested_subset(y, 128, 1000)
    b = nested_subset(y, 128, 1000)
    c = nested_subset(y, 128, 1001)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
