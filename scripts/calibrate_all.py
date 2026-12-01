"""임계값 보정을 모든 방법으로 넓힌 비교 (calibrate.py 와 같은 규칙: val 에서 균형 정확도 최대인 전역 임계값 하나).
레포 루트에서:  python scripts/calibrate_all.py <out_dir>
바닐라·DAB·m1 평균·m1 상한·m2·학생 전부. val 결과가 없는 방법은 임계값 0 값만 나온다.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.dab_eval import RAW, load_methods, question_table  # noqa: E402

TAGS = ["qwen3b", "qwen7b", "internvl8b", "qwen3vl8b", "llavaov7b"]
SEEDS = [1, 2, 3]
out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)


def best_threshold(score, yes):
    s = np.unique(score)
    cands = np.concatenate([[s[0] - 1.0], (s[:-1] + s[1:]) / 2, [s[-1] + 1.0]])
    pos, neg = np.sort(score[yes]), np.sort(score[~yes])
    tpr = 1 - np.searchsorted(pos, cands, side="right") / len(pos)
    tnr = np.searchsorted(neg, cands, side="right") / len(neg)
    ba = (tpr + tnr) / 2
    best = ba.max()
    i = int(np.flatnonzero(np.isclose(ba, best, rtol=0, atol=1e-12))[0])
    j = i
    while j + 1 < len(ba) and np.isclose(ba[j + 1], best, rtol=0, atol=1e-12):
        j += 1
    return float((cands[i] + cands[j]) / 2)


def frame(tag, seed, split):
    Q = question_table(seed, split)
    M = dict(load_methods(tag, seed, split))
    f = f"{RAW}/m1/coco2017_s{seed}_m1_agg_{split}_{tag}.csv"
    if os.path.exists(f):   # m1 평균: ∀ 평균 / ∃ max (M2-Mean 학생 규칙과 같은 꼴)
        A = pd.read_csv(f).drop_duplicates("qid").set_index("qid")
        fam = A.qtype.str.split("_").str[0]
        M["M1mean"] = A.m_mean.where(fam == "forall", A.m_max).astype(float)
    return Q.join(pd.DataFrame(M), how="left"), list(M)


def metrics(d, col, thr):
    pred = d[col] > thr
    out = {}
    for fam in ("forall", "exists"):
        m = d.family == fam
        y, p = d.yes[m], pred[m]
        out[fam] = dict(acc=float((p == y).mean()), hit=float(p[y].mean()), fy=float(p[~y].mean()))
    return out


rows = []
for tag in TAGS:
    for seed in SEEDS:
        if not glob.glob(f"{RAW}/vanilla/coco2017_s{seed}_e1_test_{tag}.csv"):
            continue
        V, vcols = frame(tag, seed, "val")
        for split in ("test", "test_unseen", "test_extN"):
            if not os.path.exists(f"data/splits/coco2017_seed{seed}/{split}.jsonl"):
                continue
            T, tcols = frame(tag, seed, split)
            for col in tcols:
                d = T[T[col].notna()]
                if not len(d):
                    continue
                rules = {"0": 0.0}
                if col in vcols and V[col].notna().any():
                    v = V[V[col].notna()]
                    rules["cal"] = best_threshold(v[col].to_numpy(float), v.yes.to_numpy(bool))
                for rule, thr in rules.items():
                    mm = metrics(d, col, thr)
                    rows.append(dict(tag=tag, seed=seed, split=split, method=col, rule=rule, thr=thr, n=len(d),
                                     fa_acc=mm["forall"]["acc"], fa_hit=mm["forall"]["hit"], fa_fy=mm["forall"]["fy"],
                                     ex_acc=mm["exists"]["acc"], ex_hit=mm["exists"]["hit"], ex_fy=mm["exists"]["fy"]))

R = pd.DataFrame(rows)
R["all_acc"] = (R.fa_acc + R.ex_acc) / 2
R.to_csv(f"{out_dir}/calib_all.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
pct = ["fa_acc", "fa_hit", "fa_fy", "ex_acc", "ex_hit", "ex_fy", "all_acc"]
P = R.assign(**{c: (R[c] * 100).round(1) for c in pct})

print("[7B seed 1, 세트별]")
print(P[(P.tag == "qwen7b") & (P.seed == 1)].drop(columns=["tag", "seed"]).round({"thr": 2}).to_string(index=False))

print("\n[test, seed 평균 (n_seed)]")
g = R[R.split == "test"].groupby(["tag", "method", "rule"])
G = (g[pct].mean() * 100).round(1)
G["n_seed"] = g.seed.nunique()
G["thr"] = g.thr.mean().round(2)
print(G.to_string())
