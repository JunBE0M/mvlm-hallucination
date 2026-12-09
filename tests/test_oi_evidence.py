"""scripts/oi_evidence_analysis.py 의 정의 점검 (CPU, 공동 판단 점수를 쓰지 않는다)"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
oe = pytest.importorskip("oi_evidence_analysis")
sm = oe.sm

HAVE = os.path.exists("data/openimages/oi_s1_main.jsonl") and os.path.exists(f"{oe.RAW}/oi_s1_m1_single_qwen7b.csv")


@pytest.mark.skipif(not HAVE, reason="OI 문항·단일 사진 점수 없음")
def test_pairs_and_strata_vars():
    P = oe.oi_pair_table(1)
    assert (P.kind == "A").sum() == 240 and (P.kind == "B").sum() == 240
    s = oe.oi_single("qwen7b", 1)
    C = oe.add_strata_vars(sm.add_cov(P, s), s)
    ok = C[C.ok]
    assert len(ok) > 450
    for r in ok.head(50).itertuples():
        if r.kind == "B":       # h = 모두 없음 묶음 사진들의 s 최댓값
            assert np.isclose(r.x, r.E_ext.max())
            assert len(r.E_ext) == r.N and np.isclose(r.E_one[r.pos], s[(r.cls, r.dec_id)])
        else:                   # x = 반례 사진의 s
            assert np.isclose(r.x, s[(r.cls, r.dec_id)])


def test_mean_prediction_is_d_over_N():
    rows = []
    rng = np.random.default_rng(0)
    for i, N in enumerate([2, 4, 6, 8] * 3):
        sur = list(rng.normal(-3, 2, N - 1))
        dec, cnt = 5.0, -4.0
        rows.append(dict(kind="B", N=N, ok=True, E_one=np.array([dec] + sur), E_ext=np.array([cnt] + sur),
                         d=dec - cnt, **{f"y_{q}": 0.0 for q in sm.QS}, **{f"n_{q}": 0.0 for q in sm.QS}))
    C = pd.DataFrame(rows)
    P = oe.pred_delta(C, "Any", 0.0)
    assert np.allclose(P["mean"], C.d / C.N)
    P = oe.pred_delta(C, "None", 0.0)      # None 도 정답 Yes − 정답 No 방향의 양수
    assert np.allclose(P["mean"], C.d / C.N)
