"""실험 C(증거 강도 매칭)의 보충 점검: N별 균형, 매칭 표본 안의 사진 재사용 (docs/claims_evidence_map.md S2, 사후). CPU, 레포 루트에서:

    python scripts/c_dependence_check.py     # 출력 OUT (기본 results/evidence_cd/c_dependence)

scripts/strength_match.py 의 공변량 계산과 매칭 함수를 그대로 불러 주 분석 L2 (모델 × N 층, 허용 거리 0.5)를 다시 만든다.
공동 판단 점수는 읽지 않는다 (공변량 = 단일 사진 점수만).
  1 재현: 매칭 쌍 수가 docs/evidence_cd.md 2절의 표(L2)와 같은가
  2 N별 SMD: 공변량 4개와 d 의 (A − B) / 전체 표본 sd (N 칸마다). 기존 보고는 N 을 합친 SMD 와 N별 평균이다
  3 재사용: 매칭 표본 안에서 (클래스, 사진)이 몇 쌍에 쓰이는가, A·B 양쪽에 쓰이는 비율, 클래스 수(재추출 단위)
"""
from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strength_match as SM  # noqa: E402

OUT = os.environ.get("OUT", "results/evidence_cd/c_dependence")
EXPECT = {"qwen3b": (127, 112, 106, 83), "qwen7b": (116, 81, 76, 55), "qwen3vl8b": (217, 207, 187, 184),
          "internvl8b": (248, 240, 220, 218), "llavaov7b": (196, 173, 140, 127)}
COVS = SM.COV["L2"] + ["d"]


def main():
    os.makedirs(OUT, exist_ok=True)
    cov = SM.load_cov()
    lines, smd_rows, reuse_rows = [], [], []
    for tag, C in cov.items():
        lev, by, cal, pos = SM.SAMPLES["L2"]
        pr = SM.match(C, SM.COV[lev], cal, by, pos)
        ia, ib = [p[0] for p in pr], [p[1] for p in pr]
        A, B = C.loc[ia], C.loc[ib]
        counts = tuple(int((A.N == n).sum()) for n in (2, 4, 6, 8))
        lines.append(f"{SM.MODELS[tag]}: L2 매칭 쌍 N=2/4/6/8 = {counts} (문서 {EXPECT[tag]}) {'같음' if counts == EXPECT[tag] else '다름'}")
        full = C[C.ok]
        sd = {c: np.sqrt((full[full.kind == 'A'][c].var() + full[full.kind == 'B'][c].var()) / 2) for c in COVS}
        for n in (2, 4, 6, 8):
            a, b = A[A.N == n], B[B.N == n]
            fa, fb = full[(full.kind == "A") & (full.N == n)], full[(full.kind == "B") & (full.N == n)]
            for c in COVS:
                smd_rows.append(dict(model=SM.MODELS[tag], N=n, cov=c, before=(fa[c].mean() - fb[c].mean()) / sd[c],
                                     after=(a[c].mean() - b[c].mean()) / sd[c]))
        use = Counter()
        side = {}
        for kind, D in (("A", A), ("B", B)):
            for r in D.itertuples():
                for i in [r.dec_id, r.cnt_id] + list(r.sur_ids):
                    use[(r.cls, i)] += 1
                    side.setdefault((r.cls, i), set()).add(kind)
        v = np.array(list(use.values()))
        reuse_rows.append(dict(model=SM.MODELS[tag], pairs=len(pr) * 2, images=len(use), multi=float((v >= 2).mean()),
                               max_use=int(v.max()), both_AB=float(np.mean([len(s) == 2 for s in side.values()])),
                               classes=int(pd.concat([A.cls, B.cls]).nunique()),
                               slots_per_image=float(v.sum() / len(use))))
    S = pd.DataFrame(smd_rows)
    S.to_csv(f"{OUT}/smd_by_N.csv", index=False)
    Ru = pd.DataFrame(reuse_rows)
    Ru.to_csv(f"{OUT}/reuse.csv", index=False)
    pd.set_option("display.width", 220)
    lines.append("\nN별 |SMD| 최대 (공변량 4개와 d, 매칭 전 → 뒤)")
    m = S.assign(b=S.before.abs(), a=S.after.abs()).groupby(["model", "N"]).agg(before=("b", "max"), after=("a", "max")).reset_index()
    lines.append(m.pivot(index="model", columns="N", values="after").round(2).to_string())
    lines.append("매칭 전")
    lines.append(m.pivot(index="model", columns="N", values="before").round(2).to_string())
    lines.append("\nN별 SMD (매칭 뒤, 부호 포함): 공변량별")
    lines.append(S.pivot_table(index=["model", "cov"], columns="N", values="after").round(2).to_string())
    lines.append("\n매칭 표본 안의 (클래스, 사진) 재사용: 쌍 수(A+B), 서로 다른 사진, 두 쌍 이상에 쓰인 비율, 최대 사용, A·B 양쪽 비율, 클래스 수, 사진당 평균 사용")
    lines.append(Ru.round(3).to_string(index=False))
    txt = "\n".join(lines)
    print(txt)
    open(f"{OUT}/report.txt", "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
