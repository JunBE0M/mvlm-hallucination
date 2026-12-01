"""Ours 판정 방법 선택 (COCO val) -> 동결 -> test / MIHBench 1회 평가. GPU 불필요.

    python -m src.ours_select --stage val     # 후보 비교, 선택 결과를 results/ours_calib/selection.json 에 기록
    python -m src.ours_select --stage test    # selection.json 의 방법(동결)으로 COCO test + MIHBench 평가

후보 (모두 라벨 미사용, 조정값 없음):
  raw       원래 질문으로 격리 판독(m2), min_i m_i > 0                               (기존 Ours)
  otsu_pos  m2 점수에서 N별로 이미지 위치마다 중앙값을 빼고(위치 편향 제거) 그 N 의 이미지 점수 전체에
            Otsu 임계값 t 를 구해 min_i m_i > t  (평가 세트 분포를 쓰는 transductive 방식)
  exq       ∃ 문장으로 격리 판독(m2_exq, src.isolated --readout_q exists), min_i m_i > 0
선택 기준 (사전 고정): val 의 ∀ accuracy 를 모델 × seed 로 평균한 값이 가장 큰 후보. 차이 < 0.005 면 목록 앞쪽(단순한 쪽).
∃ 문항은 모든 후보에서 기존 Ours(max_i m_i > 0) 그대로 (val 에서 이미 .93–.95).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from .agg_analysis import auc
from .ours_calib import otsu

CANDS = ["raw", "otsu_pos", "exq"]
RAW = "results/coco2017_custom/raw"
OUT = "results/ours_calib"


def scores(d: pd.DataFrame, cand: str) -> np.ndarray:
    """∀ 문항 DataFrame -> 판정 점수 (>0 이면 Yes)."""
    ms = d["m_list"].map(json.loads)
    if cand in ("raw", "exq"):
        return ms.map(min).to_numpy()
    s = np.full(len(d), np.nan)
    for N, idx in d.groupby("N").indices.items():
        M = np.stack(ms.iloc[idx].to_numpy())
        M = M - np.median(M, 0) + np.median(M)
        s[idx] = M.min(1) - otsu(M.ravel())
    return s


def metr(s, y):
    p = s > 0
    tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
    return dict(n=len(y), acc=(p == y).mean(), F1=2 * tp / (2 * tp + fp + fn) if tp else 0.0, yes_ratio=p.mean(),
                AUC=auc(s[y], s[~y]))


def load(cand, split):
    """-> list of (data, tag, seed, DataFrame(∀ only))"""
    out = []
    sub, key = ("m2_exq", "m2exq") if cand == "exq" else ("m2", "m2")
    for fn in sorted(glob.glob(f"{RAW}/{sub}/coco2017_s*_{key}_post_{split}_*.csv")):
        m = re.search(r"_s(\d)_.*_(\w+)\.csv$", fn)
        d = pd.read_csv(fn)
        d = d[d["qtype"].str.startswith("forall")].reset_index(drop=True)
        out.append((f"COCO-{split}", m.group(2), int(m.group(1)), d))
    if split == "test":
        for fn in sorted(glob.glob(f"results/mihbench/raw/{key}_*.csv")):
            tag = re.search(rf"{key}_(\w+)\.csv$", fn).group(1)
            d = pd.read_csv(fn).merge(pd.read_json("data/mihbench/all.jsonl", lines=True)[["qid", "split"]], on="qid")
            for sp, g in list(d.groupby("split")) + [("all3", d)]:
                out.append((f"MIH-{sp}", tag, 0, g.reset_index(drop=True)))
    return out


def evaluate(cands, split):
    rows = []
    for c in cands:
        for data, tag, seed, d in load(c, split):
            y = (d["answer"] == "Yes").to_numpy()
            rows.append(dict(data=data, cand=c, tag=tag, seed=seed, **metr(scores(d, c), y)))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], required=True)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    sel_file = f"{OUT}/selection.json"
    if a.stage == "val":
        r = evaluate(CANDS, "val")
        r.to_csv(f"{OUT}/select_val.csv", index=False, float_format="%.4f")
        cell = r.groupby(["cand", "tag"])[["acc", "F1", "yes_ratio", "AUC"]].mean()
        print(cell.round(3).unstack("tag").to_string())
        n_cells = r.groupby("cand").size()
        assert n_cells.nunique() == 1, f"후보별 (model, seed) 셀 수가 다름: {n_cells.to_dict()}"
        mean = r.groupby("cand")["acc"].mean().reindex(CANDS)
        print("\nval ∀ accuracy (model × seed 평균):\n" + mean.round(4).to_string())
        best = mean.idxmax()
        for c in CANDS:                       # 차이 < .005 면 앞쪽(단순한) 후보
            if mean[best] - mean[c] < 0.005:
                best = c
                break
        json.dump(dict(selected=best, val_forall_acc=mean.round(4).to_dict(), n_cells=int(n_cells.iloc[0]),
                       rule="max mean val forall acc over model×seed; ties (<.005) -> earlier in " + str(CANDS)),
                  open(sel_file, "w"), indent=1)
        print("selected:", best)
    else:
        sel = json.load(open(sel_file))["selected"]
        r = evaluate(sorted({"raw", sel}), "test")      # 선택된 방법 + 기존 Ours(비교용)
        r.to_csv(f"{OUT}/test_frozen_{sel}.csv", index=False, float_format="%.4f")
        with pd.option_context("display.width", 200):
            print(f"frozen selection: {sel}")
            print(r.groupby(["data", "cand", "tag"])[["acc", "F1", "yes_ratio", "AUC"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
