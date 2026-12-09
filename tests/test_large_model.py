"""scripts/large_model_analysis.py 의 γ 차이 계산 점검 (CPU, 합성 자료)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import large_model_analysis as lm  # noqa: E402


def _synth(gamma, rng, n=200):
    rows = []
    for N in (2, 4, 6, 8):
        for i in range(n):
            rows.append(dict(seed=1, pair_id=f"p{N}_{i}", N=N, cls=f"c{i % 10}", delta=8 * N ** -gamma * rng.uniform(0.5, 1.5)))
    return pd.DataFrame(rows).set_index(["seed", "pair_id", "N"])


def test_same_data_zero_diff():
    rng = np.random.default_rng(0)
    A = _synth(1.0, rng)
    est, lo, hi = lm.paired_gamma_diff(A, A.copy(), 200, rng, by_class=False)
    assert abs(est) < 1e-12 and abs(lo) < 1e-12 and abs(hi) < 1e-12


def test_recovers_gamma_difference():
    rng = np.random.default_rng(1)
    A, B = _synth(0.5, rng), _synth(1.0, rng)
    assert abs(lm.gamma_vec(A) - 0.5) < 0.1 and abs(lm.gamma_vec(B) - 1.0) < 0.1
    for by_class in (False, True):
        est, lo, hi = lm.paired_gamma_diff(A, B, 300, rng, by_class=by_class)
        assert lo < est < hi < 0 and abs(est + 0.5) < 0.15
