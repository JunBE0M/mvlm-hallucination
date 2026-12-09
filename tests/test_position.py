"""scripts/position_analysis.py 의 정의 점검 (합성 자료, CPU)"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import position_analysis as pa  # noqa: E402


def test_gamma_exact():
    assert np.isclose(pa.gamma({n: 3.0 * n ** -0.8 for n in pa.NS}), 0.8)
    assert np.isnan(pa.gamma({2: 1.0, 4: -0.1}))


def test_cell_fit_recovers_gamma_and_bins():
    rows = []
    for m, a in (("x", 1.0), ("y", 2.0)):
        for b, c in (("앞", 0.0), ("가운데", -0.3), ("뒤", 0.4)):
            for n in pa.BIN_NS[b]:
                rows.append(dict(model=m, bin=b, N=n, mean=a * np.exp(c) * n ** -1.1, n=30))
    g, cb = pa.cell_fit(pd.DataFrame(rows), ["x", "y"])
    assert np.isclose(g, 1.1) and np.isclose(cb["가운데"], -0.3) and np.isclose(cb["뒤"], 0.4)
    eff, *_ = pa.effect(pd.DataFrame(rows), ["x", "y"])
    assert np.isclose(eff, 1.1 * np.log(4) - 0.7)


def test_pos_bin():
    assert [pa.pos_bin(p, 8) for p in (0, 3, 7)] == ["앞", "가운데", "뒤"]
    assert [pa.pos_bin(p, 2) for p in (0, 1)] == ["앞", "뒤"]
