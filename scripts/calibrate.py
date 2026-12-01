"""임계값 보정 (docs/b_controls.md 12절, 사전 기록 2026-11-30 18:45). 12절의 숫자를 낸 스크립트 그대로.
python scripts/calibrate.py <out_dir>   (레포 루트에서 실행)
임계값은 val 에서만 고르고, test / test_unseen / test_extN 에는 고른 값을 적용만 한다.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.dab_eval import load_methods, question_table  # noqa: E402

TAGS = ["qwen3b", "qwen7b", "internvl8b"]
SEEDS = [1, 2, 3]
METHODS = ["base", "M2", "B[both]"]
NAMES = {"base": "바닐라", "M2": "M2", "B[both]": "b"}
out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)


def best_threshold(score, yes):
    """균형 정확도 최대 임계값 (pred = score > t). 최대 구간이 여러 개면 첫 구간의 가운데."""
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
    M = load_methods(tag, seed, split)
    cols = {NAMES[m]: M[m] for m in METHODS if m in M}
    return Q.join(pd.DataFrame(cols), how="inner"), list(cols)


def metrics(d, col, thr):
    """thr: 스칼라 또는 문항별 임계값 Series. ∀ / ∃ 각각."""
    t = thr if np.isscalar(thr) else thr.loc[d.index]
    pred = d[col] > t
    out = {}
    for fam in ("forall", "exists"):
        m = d.family == fam
        y, p = d.yes[m], pred[m]
        hit, fy = float(p[y].mean()), float(p[~y].mean())
        out[fam] = dict(acc=float((p == y).mean()), bacc=(hit + 1 - fy) / 2, hit=hit, false_yes=fy)
    return out


rows, thr_rows = [], []
for tag in TAGS:
    for seed in SEEDS:
        V, cols = frame(tag, seed, "val")
        for col in cols:
            v = V[V[col].notna()]
            g = best_threshold(v[col].to_numpy(float), v.yes.to_numpy(bool))
            perN = {int(n): best_threshold(v[v.N == n][col].to_numpy(float), v[v.N == n].yes.to_numpy(bool))
                    for n in sorted(v.N.unique())}
            ns = np.array(sorted(perN))
            slope, icpt = np.polyfit(np.log(ns), np.array([perN[n] for n in ns]), 1)
            thr_rows.append(dict(tag=tag, seed=seed, method=col, global_=g, **{f"N{n}": perN[n] for n in ns},
                                 loglin_slope=slope, loglin_icpt=icpt))
            splits = ["test"] + (["test_unseen", "test_extN"] if (tag == "qwen7b" and seed == 1) else [])
            for split in splits:
                if not os.path.exists(f"data/splits/coco2017_seed{seed}/{split}.jsonl"):
                    continue
                Tt, tcols = frame(tag, seed, split)
                if col not in tcols:
                    continue
                d = Tt[Tt[col].notna()]
                rules = {"임계값0": 0.0, "전역": g}
                if split == "test_extN":
                    rules["N별(logN 외삽)"] = d.N.map(lambda n: icpt + slope * np.log(n))
                    rules["N별(N=8 값)"] = d.N.map(lambda n: perN[8])
                else:
                    rules["N별"] = d.N.map(perN)
                for rule, thr in rules.items():
                    for fam, mm in metrics(d, col, thr).items():
                        rows.append(dict(tag=tag, seed=seed, split=split, method=col, rule=rule, family=fam, **mm))

R, TH = pd.DataFrame(rows), pd.DataFrame(thr_rows)
R.to_csv(f"{out_dir}/calib_metrics.csv", index=False)
TH.to_csv(f"{out_dir}/calib_thresholds.csv", index=False)
pd.set_option("display.width", 220)

order = {"바닐라": 0, "M2": 1, "b": 2}
rorder = {"임계값0": 0, "전역": 1, "N별": 2, "N별(logN 외삽)": 3, "N별(N=8 값)": 4}
for fam in ("forall", "exists"):
    t = R[(R.split == "test") & (R.family == fam)]
    g = t.groupby(["tag", "method", "rule"]).agg(acc=("acc", "mean"), acc_sd=("acc", "std"), bacc=("bacc", "mean"),
                                                  hit=("hit", "mean"), false_yes=("false_yes", "mean")).reset_index()
    g = g.assign(_m=g.method.map(order), _r=g.rule.map(rorder)).sort_values(["tag", "_m", "_r"]).drop(columns=["_m", "_r"])
    print(f"\n[test, {fam}, seed 1·2·3 평균]")
    print((g.assign(**{c: (g[c] * 100).round(1) for c in ["acc", "acc_sd", "bacc", "hit", "false_yes"]})).to_string(index=False))

for split in ("test_unseen", "test_extN"):
    t = R[(R.split == split)]
    print(f"\n[{split}, qwen7b seed 1]")
    print(t.assign(**{c: (t[c] * 100).round(1) for c in ["acc", "bacc", "hit", "false_yes"]})
          .drop(columns=["tag", "seed", "split"]).to_string(index=False))

print("\n[val 에서 고른 임계값, qwen7b]")
print(TH[TH.tag == "qwen7b"].round(2).to_string(index=False))
