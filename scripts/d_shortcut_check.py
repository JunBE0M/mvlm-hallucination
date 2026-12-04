"""실험 D 원자료로 "균일 무작위 한 장 선택" 가설을 시험한다 (docs/prior_work_detail.md 4-3절, 사후). CPU, 레포 루트에서:

    python scripts/d_shortcut_check.py      # 출력 OUT (기본 results/evidence_cd/shortcut_check)

입력 (읽기만 함): results/evidence_cd/d_raw/comp_s1_e1_{tag}.csv, raw/m1/coco2017_s1_m1_single_test_{tag}.csv
가설 H_U: 모델이 사진 8장 가운데 한 장을 균일하게 무작위로 골라, 그 한 장에 대한 판단으로 답한다.
  예측 1 (k=0 기준 비례): Yes(k) = Yes(0) × (8 − k) / 8. 있음 사진을 골랐을 때 k=0 과 같은 비율로 Yes, 없음 사진이면 No.
  예측 2 (사진별 단일 판단): Yes(시퀀스) = 8장 가운데 단일 사진 점수 m1 > 0 인 사진의 비율. k 별로 평균.
  두 예측 모두 All 과 Any 에 똑같이 적용된다 (한 장만 보면 질문의 양화사를 쓸 수 없다).
이 시험이 배제하는 것은 H_U 뿐이다. 자리·내용에 따라 고르는 사진이 달라지는 선택 방식은 배제하지 않는다.
재추출: 시퀀스(100개) 단위, 2,000회, default_rng(0).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

OUT = os.environ.get("OUT", "results/evidence_cd/shortcut_check")
NB = int(os.environ.get("NB", 2000))
TAGS = {"qwen7b": "Qwen2.5-VL-7B", "internvl8b": "InternVL3-8B"}


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, lines = [], []
    for tag, name in TAGS.items():
        d = pd.read_csv(f"results/evidence_cd/d_raw/comp_s1_e1_{tag}.csv").drop_duplicates("qid")
        s = pd.read_csv(f"results/coco2017_custom/raw/m1/coco2017_s1_m1_single_test_{tag}.csv").drop_duplicates(["cls", "image_id"])
        sj = s.set_index(["cls", "image_id"]).m
        d["k"] = d.qid.str.extract(r"_k(\d)__")[0].astype(int)
        d["q"] = np.where(d.qtype.str.startswith("forall"), "All", "Any")
        d["seq"] = d.pair_id
        d["yes"] = (d.m > 0).astype(float)
        d["pred2"] = [np.mean([sj[(c, i)] > 0 for i in json.loads(l)]) for c, l in zip(d.cls, d.image_ids)]
        for q, g in d.groupby("q"):
            y0 = g[g.k == 0].yes.mean()
            seqs = g.seq.unique()
            piv_y = g.pivot(index="seq", columns="k", values="yes").loc[seqs]
            piv_p = g.pivot(index="seq", columns="k", values="pred2").loc[seqs]
            B = rng.integers(0, len(seqs), (NB, len(seqs)))
            for k in range(9):
                obs = piv_y[k].to_numpy()
                p1 = y0 * (8 - k) / 8
                p2 = piv_p[k].to_numpy()
                y0b = piv_y[0].to_numpy()[B].mean(1)
                diff1 = obs[B].mean(1) - y0b * (8 - k) / 8          # 관측 − 예측 1 (Yes(0) 의 흔들림 포함)
                diff2 = obs[B].mean(1) - p2[B].mean(1)
                rows.append(dict(model=name, q=q, k=k, obs=100 * obs.mean(), pred1=100 * p1, pred2=100 * p2.mean(),
                                 d1_lo=100 * np.percentile(diff1, 2.5), d1_hi=100 * np.percentile(diff1, 97.5),
                                 d2_lo=100 * np.percentile(diff2, 2.5), d2_hi=100 * np.percentile(diff2, 97.5)))
    T = pd.DataFrame(rows)
    T.to_csv(f"{OUT}/shortcut.csv", index=False)
    pd.set_option("display.width", 200)
    lines.append("Yes 비율 (%): 관측, 예측 1 (k=0 비례), 예측 2 (사진별 단일 판단의 Yes 비율), 관측 − 예측의 95% CI (시퀀스 재추출)")
    lines.append(T.round(1).to_string(index=False))
    for (name, q), g in T.groupby(["model", "q"]):
        g = g[(g.k >= 1) & (g.k <= 7)]
        n1 = int(((g.d1_hi < 0) | (g.d1_lo > 0)).sum())
        n2 = int(((g.d2_hi < 0) | (g.d2_lo > 0)).sum())
        lines.append(f"{name} {q}: k=1–7 중 예측 1 과 다른 칸 {n1}/7, 예측 2 와 다른 칸 {n2}/7 (CI 가 0 을 벗어남)")
    txt = "\n".join(lines)
    print(txt)
    open(f"{OUT}/report.txt", "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
