"""토큰 수 통제의 해상도별 요약과, 점수(margin)·기준점 요약 (docs/final_verification.md 2.5–2.6). 기존 결과의 재집계. CPU, 레포 루트에서:

    python scripts/margin_calibration.py [--out results/coco2017_custom/analysis/margin_calibration.txt]

2.5 토큰 수 통제: 칸마다 사진당 토큰, 총 시각 토큰, 전체 입력 길이, 그 해상도의 단일 사진 AUC·적중·거짓 Yes·점수 차 (results/tokctl/analysis/cells_*.csv).
    회귀 계수와 구간은 scripts/token_reg_check.py 의 출력 (reg_check.csv) 을 그대로 싣는다.
2.6 점수와 기준점: 바닐라의 N × 정답별 점수 평균, 임계값 0 의 거짓 Yes (정답 No 에 Yes)·거짓 No (정답 Yes 에 No), AUC 와 정확도.
    COCO val 에서 고른 임계값을 외부 데이터에 적용한 기존 결과 (val_thresholds.csv) 를 함께 싣는다. test 에서 임계값을 고르지 않는다.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bench_mih import auc  # noqa: E402

NAMES = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B", "internvl8b": "InternVL3-8B", "llavaov7b": "LLaVA-OV-7B",
         "idefics3": "Idefics3-8B", "gemma4": "Gemma 4 12B"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_raw", default="results/coco2017_custom/raw")
    ap.add_argument("--out", default="results/coco2017_custom/analysis/margin_calibration.txt")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    L = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        L.append(s)

    say("######## 2.5 토큰 수 통제: 칸별 토큰 수, 입력 길이, 그 해상도의 단일 사진 인식 (seed 1 의 단일 사진 판독)")
    for tag in ("qwen3b", "qwen7b", "qwen3vl8b"):
        p = f"results/tokctl/analysis/cells_{tag}.csv"
        if not os.path.exists(p):
            continue
        T = pd.read_csv(p)
        T = T.assign(k=T.k.str.replace("k", "").replace({"133": "4/3", "050": "1/2", "033": "1/3", "025": "1/4"}))
        say(f"--- {NAMES[tag]}")
        say(T[["arm", "N", "k", "사진당_토큰", "총_시각_토큰", "시퀀스_길이", "auc_forall", "delta", "single_auc1", "single_hit", "single_fy", "single_d", "w"]]
            .rename(columns={"arm": "실험", "single_auc1": "단일 AUC", "single_hit": "단일 적중", "single_fy": "단일 거짓 Yes", "single_d": "단일 점수 차 d",
                             "auc_forall": "∀ AUC", "delta": "Δ"}).round(3).to_string(index=False))
    if os.path.exists("results/tokctl/analysis/reg_check.csv"):
        R = pd.read_csv("results/tokctl/analysis/reg_check.csv")
        say("\n회귀 log(평균 Δ) = a + b_N · log N + b_T · log(총 시각 토큰) 의 계수 [95% 구간] (scripts/token_reg_check.py)")
        f = lambda x, lo, hi: f"{x:+.2f}" if pd.isna(lo) else f"{x:+.2f} [{lo:+.2f}, {hi:+.2f}]"  # noqa: E731
        say(pd.DataFrame({"모델": R.모델, "방법": R.방법, "b_N": [f(*v) for v in zip(R.b_N, R.b_N_lo, R.b_N_hi)],
                          "b_T": [f(*v) for v in zip(R.b_T, R.b_T_lo, R.b_T_hi)]}).to_string(index=False))

    say("\n######## 2.6 바닐라의 점수와 기준점 (COCO test, seed 3개를 합침). 칸: 점수 평균 (정답 Yes / 정답 No), 거짓 Yes, 거짓 No, AUC, 임계값 0 정확도")
    rows = []
    for tag, name in NAMES.items():
        parts = [pd.read_csv(p).drop_duplicates("qid").assign(seed=S) for S in (1, 2, 3)
                 if os.path.exists(p := f"{a.base_raw}/vanilla/coco2017_s{S}_e1_test_{tag}.csv")]
        if not parts:
            continue
        D = pd.concat(parts, ignore_index=True)
        D["yes"] = D.answer == "Yes"
        for fam, lab in (("forall", "All"), ("exists", "Any")):
            f = D[D.qtype.str.startswith(fam)]
            for n in [2, 4, 6, 8, 0]:
                g = f[f.N == n] if n else f
                rows.append({"모델": name, "질문": lab, "N": n or "전체", "문항": len(g), "점수 평균 (Yes / No)": f"{g.m[g.yes].mean():+.2f} / {g.m[~g.yes].mean():+.2f}",
                             "거짓 Yes": round(float((g.m[~g.yes] > 0).mean()), 3), "거짓 No": round(float((g.m[g.yes] <= 0).mean()), 3),
                             "AUC": round(float(np.mean([auc(x.m, x.yes) for _, x in g.groupby("seed")])), 3),
                             "정확도": round(float(((g.m > 0) == g.yes).mean()), 3)})
    T = pd.DataFrame(rows)
    say(T[T.질문 == "All"].to_string(index=False))
    say("\nAny 는 전체만")
    say(T[(T.질문 == "Any") & (T.N == "전체")].to_string(index=False))
    for name, p in (("MIHBench", "results/mihbench/analysis/extra/val_thresholds.csv"), ("Visual Haystacks", "results/vhs/analysis/extra/val_thresholds.csv")):
        if os.path.exists(p):
            say(f"\nCOCO val 에서 고른 임계값을 {name} 에 적용한 기존 결과 ({p})")
            say(pd.read_csv(p).round(3).to_string(index=False)[:6000])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
