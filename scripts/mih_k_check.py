"""MIHBench Existence의 반례 수(k)별 반응 (docs/prior_work_detail.md 3-3절, 사후). CPU, 레포 루트에서:

    python scripts/mih_k_check.py      # 출력 OUT (기본 results/mihbench/analysis/k_check)

입력 (읽기만 함): data/mih/existence.jsonl (coco_n_absent, label_consistent), results/mihbench/raw/mih_e1_{tag}.csv (바닐라)
부분집합: label_consistent (공식 라벨 = COCO 주석). k = COCO 주석상 객체 없는 사진 수 (N = 3).
주의: k 묶음마다 출처 분할이 다르다 (k = 1 은 대부분 adversarial, k = 3 은 대부분 random·popular). 통제된 비교가 아니다.
재추출: 문항 단위 2,000회, default_rng(0).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

OUT = os.environ.get("OUT", "results/mihbench/analysis/k_check")
NB = int(os.environ.get("NB", 2000))
TAGS = {"qwen7b": "Qwen2.5-VL-7B", "qwen3b": "Qwen2.5-VL-3B", "internvl8b": "InternVL3-8B"}


def main():
    os.makedirs(OUT, exist_ok=True)
    Q = pd.DataFrame([json.loads(l) for l in open("data/mih/existence.jsonl")]).set_index("qid")
    L = Q[Q.label_consistent.astype(bool)]
    rng = np.random.default_rng(0)
    rows = []
    for tag, name in TAGS.items():
        m = pd.read_csv(f"results/mihbench/raw/mih_e1_{tag}.csv").drop_duplicates("qid").set_index("qid").m
        for k in (0, 1, 2, 3):
            d = L[L.coco_n_absent == k]
            y = (m.loc[d.index] > 0).to_numpy()
            bs = y[rng.integers(0, len(y), (NB, len(y)))].mean(1)
            rows.append(dict(model=name, k=k, n=len(d), yes_pct=100 * y.mean(), lo=100 * np.percentile(bs, 2.5),
                             hi=100 * np.percentile(bs, 97.5), mean_m=float(m.loc[d.index].mean()),
                             split_adv=float((d.mih_split == "adversarial").mean())))
    T = pd.DataFrame(rows)
    T.to_csv(f"{OUT}/k_table.csv", index=False)
    lines = ["label_consistent, 바닐라, 임계값 0. split_adv = 그 k 묶음에서 adversarial 분할 문항의 비율", T.round(2).to_string(index=False)]
    for name, g in T.groupby("model", sort=False):
        mm = g.set_index("k").mean_m
        steps = [mm[0] - mm[1], mm[1] - mm[2], mm[2] - mm[3]]
        lines.append(f"{name}: 평균 m 단계 0→1 {steps[0]:.2f}, 1→2 {steps[1]:.2f}, 2→3 {steps[2]:.2f}, 첫 단계 몫 {steps[0] / sum(steps):.2f}")
    txt = "\n".join(lines)
    print(txt)
    open(f"{OUT}/report.txt", "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
