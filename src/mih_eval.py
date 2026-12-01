"""MIHBench Existence 결과 요약 (GPU 불필요).

    python -m src.mih_eval [--raw results/mihbench/raw] [--out_dir results/mihbench]

입력: results/mihbench/raw/{base,dab_a0.5,m2,m1_agg}_{tag}.csv  (logs/mihbench.sh 출력), 문항 data/mihbench/all.jsonl
출력:
  summary.csv  tag × method × split × subset : n, acc, precision, recall, F1, yes_ratio (공식 지표, pred = m>0), AUC(m)
               subset  all   = 원본 라벨 그대로 (MIHBench 공식 비교용)
                       clean = COCO val2014 annotation 과 라벨이 일치하는 문항만
                               (Yes: 3장 모두 present / No: absent ≥ 1). 라벨 잡음 영향 확인용
  by_absent.csv tag × method × split : 라벨 No 문항을 annotation 기준 absent 장수(0–3)별로 False-Yes rate
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .agg_analysis import auc
from .data import read_jsonl

METHODS = {"base": "base", "dab_a0.5": "DAB(α=.5)", "m2": "Ours", "m1_agg": "M1 (per-image)"}


def metrics(d):
    y = (d["answer"] == "Yes").to_numpy()
    p = (d["m"] > 0).to_numpy()
    tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else np.nan
    a = auc(d.loc[y, "m"], d.loc[~y, "m"]) if y.any() and (~y).any() else np.nan
    return dict(n=len(d), acc=(p == y).mean(), precision=prec, recall=rec, F1=f1, yes_ratio=p.mean(), AUC=a)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/mihbench/raw")
    ap.add_argument("--questions", default="data/mihbench/all.jsonl")
    ap.add_argument("--out_dir", default="results/mihbench")
    a = ap.parse_args(argv)
    q = pd.DataFrame(read_jsonl(a.questions))
    q["n_absent"] = q["absent_positions"].map(len)
    q["clean"] = np.where(q["answer"] == "Yes", q["n_absent"] == 0, q["n_absent"] >= 1)
    q = q[["qid", "split", "answer", "n_absent", "clean", "text_fixed"]]
    rows, rows_abs = [], []
    for fn in sorted(os.listdir(a.raw)):
        if not fn.endswith(".csv") or "m1_single" in fn:
            continue
        stem = fn[:-4]
        meth = next((k for k in sorted(METHODS, key=len, reverse=True) if stem.startswith(k + "_")), None)
        if meth is None:
            continue
        tag = stem[len(meth) + 1:]
        r = pd.read_csv(os.path.join(a.raw, fn), usecols=["qid", "m"]).merge(q, on="qid")
        for split, g in list(r.groupby("split")) + [("all3", r)]:
            for subset, h in (("all", g), ("clean", g[g["clean"]])):
                rows.append(dict(tag=tag, method=METHODS[meth], split=split, subset=subset, **metrics(h)))
            no = g[g["answer"] == "No"]
            for k, h in no.groupby("n_absent"):
                rows_abs.append(dict(tag=tag, method=METHODS[meth], split=split, n_absent=k, n=len(h),
                                     false_yes=(h["m"] > 0).mean()))
    os.makedirs(a.out_dir, exist_ok=True)
    s = pd.DataFrame(rows)
    b = pd.DataFrame(rows_abs)
    s.to_csv(os.path.join(a.out_dir, "summary.csv"), index=False, float_format="%.4f")
    b.to_csv(os.path.join(a.out_dir, "by_absent.csv"), index=False, float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(s.round(3).to_string(index=False))
        print(b.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
