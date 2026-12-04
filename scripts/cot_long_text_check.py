"""실험 B 사후 분석: 글에 적은 반례를 결론이 무시하는가 (docs/final_verification.md 7-4절). 사전 예측에 없음.

    python scripts/cot_long_text_check.py [--long results/cot_long/raw/cotlong_s1_test_Z_qwen7b.csv]

번호 줄 ("3. The third image ...")을 사진 순서에 대응시키고, 정답 No 문항에서 없는 사진의 줄에 부정 표현이 있는지,
그런데도 최종 답이 Yes 인지 N 별로 센다. 정답 Yes 문항에서는 있는 사진 줄에 부정 표현이 있는 문항과 그중 최종 No 를 센다.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cot_long_analysis as CL  # noqa: E402

NEG = re.compile(r"\b(no|not|without|absent|none|neither|nor|lacks?|lacking|missing)\b|n't", re.I)


def numbered_lines(text: str) -> dict[int, str]:
    out: dict[int, str] = {}
    for ln in str(text).splitlines():
        m = re.match(r"^\s*(?:\*\*)?(\d+)[\.\)]", ln)
        if m:
            out.setdefault(int(m.group(1)), ln)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--long", default="results/cot_long/raw/cotlong_s1_test_Z_qwen7b.csv")
    a = ap.parse_args(argv)
    Z = CL.load(a.long, "long")
    rows = []
    for q, r in Z.iterrows():
        L, n = numbered_lines(r.gen_text), int(r.N)
        absn = json.loads(r.absent_positions) if isinstance(r.absent_positions, str) else []
        full = all(k in L for k in range(1, n + 1))
        rows.append(dict(qid=q, N=n, yes=bool(r.yes), ans=r.gen_answer, full=full,
                         neg_abs=bool(full and absn and all(NEG.search(L[p + 1]) for p in absn)),
                         neg_pres=bool(full and any(NEG.search(L[k + 1]) for k in range(n) if k not in absn))))
    R = pd.DataFrame(rows)
    print(f"사진마다 번호 줄을 모두 쓴 문항: {R.full.mean():.3f}")
    print("정답 No 문항: 없는 사진 줄에 부정 표현 / 그중 최종 Yes / 거짓 Yes 중 부정을 적은 문항")
    for n, g in R[~R.yes].groupby("N"):
        w = g[g.neg_abs]
        print(f"  N={n}: {len(w)}/{len(g)}, {int((w.ans == 'Yes').sum())} ({(w.ans == 'Yes').mean():.1%}), {int(((g.ans == 'Yes') & g.neg_abs).sum())}/{int((g.ans == 'Yes').sum())}")
    print("정답 Yes 문항: 있는 사진 줄에 부정 표현이 있는 문항 / 그중 최종 No / 부정 줄 없이 최종 No")
    for n, g in R[R.yes].groupby("N"):
        w = g[g.neg_pres]
        print(f"  N={n}: {len(w)}/{len(g)}, {int((w.ans == 'No').sum())}, {int(((~g.neg_pres) & (g.ans == 'No')).sum())}")


if __name__ == "__main__":
    main()
