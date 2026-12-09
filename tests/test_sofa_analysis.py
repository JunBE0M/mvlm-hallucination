"""scripts/sofa_analysis.py 의 γ·자리 계산 점검 (CPU, 합성 자료)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import sofa_analysis as sa  # noqa: E402


def _synth(g=1.0):
    rows = []
    for N in (2, 4, 6, 8):
        for i in range(40):
            pid, pos, base = f"p{N}_{i}", i % N, 5.0
            rows.append(dict(qid=f"{pid}y", pair_id=pid, N=N, qtype="forall_yes", answer="Yes", cls=f"c{i % 5}",
                             absent_positions="[]", present_positions="[]", m=base))
            rows.append(dict(qid=f"{pid}n", pair_id=pid, N=N, qtype="forall_no", answer="No", cls=f"c{i % 5}",
                             absent_positions=f"[{pos}]", present_positions="[]", m=base - 8 * N ** -g))
    d = pd.DataFrame(rows)
    d["yes"], d["family"] = d.answer == "Yes", "forall"
    return d


def test_gamma_and_bins():
    dl = sa.deltas(_synth(1.0))
    assert abs(sa.gamma(dl) - 1.0) < 1e-9
    assert set(dl[dl.N == 2].bin) == {"앞", "뒤"} and "가운데" in set(dl[dl.N == 8].bin)
    lo, hi = sa.gamma_ci(dl, 50, np.random.default_rng(0), by_class=True)
    assert abs(lo - 1) < 1e-6 and abs(hi - 1) < 1e-6
