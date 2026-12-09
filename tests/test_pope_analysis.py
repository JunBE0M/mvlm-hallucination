"""scripts/pope_analysis.py 의 지표 계산 점검 (CPU, 합성 자료)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pope_analysis as pa  # noqa: E402


def test_metrics_basic():
    y = np.array([True, True, False, False])
    m = np.array([2.0, -1.0, 1.0, -3.0])          # TP 1, FN 1, FP 1, TN 1
    r = pa.metrics(y, m)
    assert abs(r["f1"] - 50) < 1e-9 and abs(r["acc"] - 50) < 1e-9 and abs(r["yes"] - 50) < 1e-9
    assert abs(r["auc"] - 0.75) < 1e-9


def test_weights_equal_duplication():
    rng = np.random.default_rng(0)
    y, m = rng.random(50) > .5, rng.normal(size=50)
    w = rng.integers(0, 3, 50).astype(float)
    rep = np.repeat(np.arange(50), w.astype(int))
    a, b = pa.metrics(y, m, w), pa.metrics(y[rep], m[rep])
    for k in a:
        assert abs(a[k] - b[k]) < 1e-9


def test_subjects_count():
    s = pa.subjects()
    assert len(s) == 16 and sum(v == "vanilla" for _, _, v in s) == 3


def test_wauc_matches_unweighted_with_ties():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.bench_mih import auc
    rng = np.random.default_rng(1)
    y, m = rng.random(200) > .5, rng.integers(0, 5, 200).astype(float)
    assert abs(pa.wauc(y, m, np.ones(200)) - auc(m, y)) < 1e-9
