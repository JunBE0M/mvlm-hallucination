"""Ours(M2, 격리 판독)의 라벨 없는 임계값 보정 비교 (GPU 불필요).

    python -m src.ours_calib

문제: Ours 의 이미지별 격리 점수 m_i 는 공통으로 No 쪽으로 치우쳐(1장만 보면서 "all N images" 를 묻기 때문)
      m>0 판정의 accuracy 가 낮다. AUC 는 높으므로 기준점만 옮기면 된다.
비교하는 판정 (모두 라벨 미사용. oracle 만 예외):
  base       m_full > 0
  ours_raw   agg_i m_i > 0                         (∀: min, ∃: max)
  ours_shift m_full + (agg_i m_i − mean_i m_i) > 0  (mean→agg 보정. A2: base 는 ∀ 에서 평균처럼 집계하므로
                                                     base 의 기준점을 유지하고 평균만 agg 로 교체.
                                                     = agg_i (m_i + (m_full − mean_i m_i)) : 문항별 공통 offset 제거)
  ours_otsu  평가 세트 전체의 이미지별 m_i 를 모아 Otsu 임계값 t (transductive), agg_i m_i > t
  oracle     agg_i m_i 에 라벨로 고른 최적 임계값 (상한, 참고용)
데이터: MIHBench (results/mihbench/raw/m2_*.csv), COCO 2017 분할 test (results/coco2017_custom/raw/m2/*_test_*.csv)
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd

from .agg_analysis import auc


def otsu(x, bins=256):
    x = np.asarray(x, float)
    h, e = np.histogram(x, bins=bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    s0 = np.cumsum(h * c); m0 = s0 / np.maximum(w0, 1); m1 = (s0[-1] - s0) / np.maximum(w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def best_thr_acc(s, y):
    s = np.asarray(s); o = np.argsort(s); s, y = s[o], y[o]
    # 임계값을 각 점 사이에 둘 때: Yes = s > t
    n_pos = y.sum(); acc = [(~y).sum() / len(y)]  # t < min → all Yes? 아래에서 정확히 계산
    tp = n_pos; tn = 0; best = (tp + tn) / len(y)          # t 가 최소값 아래: 전부 Yes
    for i in range(len(s)):
        if y[i]: tp -= 1
        else: tn += 1
        best = max(best, (tp + tn) / len(y))
    return best


def score_rows(df):
    ms = df["m_list"].map(json.loads)
    fam = np.where(df["qtype"].str.startswith("forall"), "forall", "exists")
    agg = np.array([min(v) if f == "forall" else max(v) for v, f in zip(ms, fam)])
    mean = ms.map(np.mean).to_numpy()
    return fam, agg, mean, ms


def evaluate(df, label):
    fam, agg, mean, ms = score_rows(df)
    y = (df["answer"] == "Yes").to_numpy()
    out = []
    for f in sorted(set(fam)):
        k = fam == f
        allm = np.concatenate(ms[k].to_numpy())
        t = otsu(allm)
        scores = {"base": df["m_full"].to_numpy()[k],
                  "ours_raw": agg[k],
                  "ours_shift": df["m_full"].to_numpy()[k] + agg[k] - mean[k],
                  "ours_otsu": agg[k] - t}
        yk = y[k]
        for name, s in scores.items():
            p = s > 0
            tp, fp, fn = (p & yk).sum(), (p & ~yk).sum(), (~p & yk).sum()
            f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            out.append(dict(data=label, family=f, method=name, n=k.sum(), acc=(p == yk).mean(), F1=f1,
                            yes_ratio=p.mean(), AUC=auc(s[yk], s[~yk])))
        out.append(dict(data=label, family=f, method="oracle_thr", n=k.sum(), acc=best_thr_acc(agg[k], yk),
                        F1=np.nan, yes_ratio=np.nan, AUC=auc(agg[k][yk], agg[k][~yk])))
    return out


def main():
    rows = []
    for fn in sorted(glob.glob("results/mihbench/raw/m2_*.csv")):
        tag = re.search(r"m2_(.+)\.csv", fn).group(1)
        d = pd.read_csv(fn)
        q = pd.read_json("data/mihbench/all.jsonl", lines=True)[["qid", "split", "absent_positions"]]
        d = d.drop(columns=["absent_positions"]).merge(q, on="qid")
        rows += [dict(r, tag=tag) for r in evaluate(d[d["split"] == "adversarial"], "MIH-adv")]
        rows += [dict(r, tag=tag) for r in evaluate(d, "MIH-all3")]
        # clean: COCO annotation 과 라벨 일치
        na = d["absent_positions"].map(len)
        clean = np.where(d["answer"] == "Yes", na == 0, na >= 1)
        rows += [dict(r, tag=tag) for r in evaluate(d[clean & (d["split"] == "adversarial")], "MIH-adv-clean")]
    for fn in sorted(glob.glob("results/coco2017_custom/raw/m2/coco2017_s*_m2_post_test_*.csv")):
        m = re.search(r"_s(\d)_m2_post_test_(.+)\.csv", fn)
        d = pd.read_csv(fn)
        rows += [dict(r, tag=m.group(2), seed=int(m.group(1))) for r in evaluate(d, "COCO-test")]
    r = pd.DataFrame(rows)
    os.makedirs("results/ours_calib", exist_ok=True)
    r.to_csv("results/ours_calib/calib.csv", index=False, float_format="%.4f")
    g = r.groupby(["data", "family", "tag", "method"], sort=False)[["acc", "F1", "yes_ratio", "AUC"]].mean()
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(g.round(3).to_string())


if __name__ == "__main__":
    main()
