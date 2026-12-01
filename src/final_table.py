"""최종 방법 비교표 (∀ 문항): base / DAB(α=.5) / M1 / Ours w/o ∃-readout / Ours. GPU 불필요.

    python -m src.final_table

Ours = 격리 판독 + ∃ 문장 판독(src.isolated --readout_q exists) + min 집계, 판정 m>0 (라벨·조정값 없음).
       판정 방법은 COCO val 에서 사전 고정 기준으로 선택 후 동결 (src.ours_select, results/ours_calib/selection.json).
Ours w/o ∃-readout = 원래 ∀ 질문으로 격리 판독 (기존 M2). ablation.
DAB 는 공식 기본값 α=0.5, base_ratio=0.2 (MIHBench 와 같은 설정).
데이터: COCO 2017 분할 test (seed 1–3, ∀ 800문항/seed, N=2/4/6/8), MIHBench Existence (N=3, adversarial/popular/random).
출력 results/final/:
  table.csv     data × model × method : acc, F1, yes_ratio, AUC (COCO 는 seed 평균, *_sd 는 seed 표준편차)
  byN.csv       COCO test N 별 accuracy (seed 평균)
  paired.csv    Ours − 비교 방법 accuracy 차이, 같은 문항 짝 bootstrap 95% CI (COCO 는 3 seed 합쳐서)
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

from .agg_analysis import auc

C = "results/coco2017_custom/raw"
M = "results/mihbench/raw"
TAGS = ["qwen3b", "qwen7b", "internvl8b"]
METHODS = ["base", "DAB(α=.5)", "M1 (per-image)", "Ours w/o ∃-readout", "Ours"]


def coco_file(method, s, tag):
    return {"base": f"{C}/vanilla/coco2017_s{s}_e1_test_{tag}.csv",
            "DAB(α=.5)": f"{C}/dab/coco2017_s{s}_dab_a0.5_test_{tag}.csv",
            "M1 (per-image)": f"{C}/m1/coco2017_s{s}_m1_agg_test_{tag}.csv",
            "Ours w/o ∃-readout": f"{C}/m2/coco2017_s{s}_m2_post_test_{tag}.csv",
            "Ours": f"{C}/m2_exq/coco2017_s{s}_m2exq_post_test_{tag}.csv"}[method]


def mih_file(method, tag):
    return {"base": f"{M}/base_{tag}.csv", "DAB(α=.5)": f"{M}/dab_a0.5_{tag}.csv", "M1 (per-image)": f"{M}/m1_agg_{tag}.csv",
            "Ours w/o ∃-readout": f"{M}/m2_{tag}.csv", "Ours": f"{M}/m2exq_{tag}.csv"}[method]


def read(fn):
    d = pd.read_csv(fn, usecols=lambda c: c in ("qid", "qtype", "N", "answer", "m"))
    return d[d["qtype"].str.startswith("forall")]


def metr(d):
    y = (d["answer"] == "Yes").to_numpy(); s = d["m"].to_numpy(); p = s > 0
    tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
    return dict(n=len(d), acc=(p == y).mean(), F1=2 * tp / (2 * tp + fp + fn) if tp else 0.0,
                yes_ratio=p.mean(), AUC=auc(s[y], s[~y]))


def boot_diff(a, b, B=2000, seed=0):
    """a, b: 같은 문항 순서의 정답 여부(0/1). acc(a) − acc(b) 와 문항 bootstrap 95% CI."""
    rng = np.random.default_rng(seed); n = len(a); d = a - b
    bs = d[rng.integers(0, n, (B, n))].mean(1)
    return d.mean(), *np.percentile(bs, [2.5, 97.5])


def main():
    rows, byN, paired = [], [], []
    for tag in TAGS:
        # COCO test
        per = {}
        for meth in METHODS:
            ds = []
            for s in (1, 2, 3):
                fn = coco_file(meth, s, tag)
                if not os.path.exists(fn):
                    continue
                d = read(fn).assign(seed=s)
                ds.append(d)
            if len(ds) != 3:
                print(f"skip COCO {tag} {meth}: {len(ds)}/3 seeds"); continue
            d = pd.concat(ds)
            if not d.groupby("seed").size().eq(800).all():
                print(f"skip COCO {tag} {meth}: incomplete {d.groupby('seed').size().to_dict()}"); continue
            per[meth] = d.set_index(["seed", "qid"])
            sm = pd.DataFrame([dict(seed=s, **metr(g)) for s, g in d.groupby("seed")])
            rows.append(dict(data="COCO-test", tag=tag, method=meth, **sm.drop(columns="seed", errors="ignore").mean(numeric_only=True),
                             **{f"{k}_sd": sm[k].std() for k in ("acc", "F1", "AUC")}))
            for N, g in d.groupby("N"):
                byN.append(dict(tag=tag, method=meth, N=N,
                                acc=np.mean([((h["m"] > 0) == (h["answer"] == "Yes")).mean() for _, h in g.groupby("seed")])))
        if "Ours" in per:
            o = per["Ours"]; co = ((o["m"] > 0) == (o["answer"] == "Yes")).astype(float)
            for meth, d in per.items():
                if meth == "Ours": continue
                cb = ((d["m"] > 0) == (d["answer"] == "Yes")).astype(float).reindex(co.index)
                assert cb.notna().all()
                paired.append(dict(data="COCO-test", tag=tag, vs=meth, **dict(zip(["diff", "lo", "hi"], boot_diff(co.to_numpy(), cb.to_numpy())))))
        # MIHBench
        q = pd.read_json("data/mihbench/all.jsonl", lines=True)[["qid", "split", "absent_positions"]]
        q["clean"] = None
        perm = {}
        for meth in METHODS:
            fn = mih_file(meth, tag)
            if not os.path.exists(fn):
                print(f"skip MIH {tag} {meth}"); continue
            d = read(fn).merge(q, on="qid")
            if len(d) != 2400:
                print(f"skip MIH {tag} {meth}: incomplete {len(d)}"); continue
            na = d["absent_positions"].map(len)
            d["clean"] = np.where(d["answer"] == "Yes", na == 0, na >= 1)
            perm[meth] = d.set_index("qid")
            for sp, g in list(d.groupby("split")) + [("all3", d)]:
                rows.append(dict(data=f"MIH-{sp}", tag=tag, method=meth, **metr(g)))
            rows.append(dict(data="MIH-adversarial-clean", tag=tag, method=meth, **metr(d[(d["split"] == "adversarial") & d["clean"]])))
        if "Ours" in perm:
            o = perm["Ours"]; o = o[o["split"] == "adversarial"]
            co = ((o["m"] > 0) == (o["answer"] == "Yes")).astype(float)
            for meth, d in perm.items():
                if meth == "Ours": continue
                cb = ((d["m"] > 0) == (d["answer"] == "Yes")).astype(float).reindex(co.index)
                paired.append(dict(data="MIH-adversarial", tag=tag, vs=meth, **dict(zip(["diff", "lo", "hi"], boot_diff(co.to_numpy(), cb.to_numpy())))))
    os.makedirs("results/final", exist_ok=True)
    t = pd.DataFrame(rows); t.to_csv("results/final/table.csv", index=False, float_format="%.4f")
    b = pd.DataFrame(byN); b.to_csv("results/final/byN.csv", index=False, float_format="%.4f")
    p = pd.DataFrame(paired); p.to_csv("results/final/paired.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        for data in ["COCO-test", "MIH-adversarial", "MIH-adversarial-clean", "MIH-all3"]:
            x = t[t["data"] == data].pivot_table(index="method", columns="tag", values=["acc", "F1", "AUC"]).reindex(METHODS)
            print(f"== {data}\n{x.round(3).to_string()}")
        if len(b):
            print("== COCO-test accuracy by N\n" + b.pivot_table(index="method", columns=["tag", "N"], values="acc").reindex(METHODS).round(3).to_string())
        if len(p):
            print("== paired: Ours − method (accuracy)\n" + p.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
