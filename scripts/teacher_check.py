"""teacher 후보 사전 확인 (docs/b_controls.md 3절, CPU).
python scripts/teacher_check.py [out_csv]   (레포 루트에서 실행)

val: 후보 teacher 점수 그 자체의 ∀/∃ AUC 와 정규화 β (증거 = M1 단일 사진 m). test 는 보지 않는다.
train: 학생이 실제로 볼 teacher 점수(m2 min / mean)의 ∀ AUC.
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.agg_analysis import auc, fit_beta  # noqa: E402
from src.dab_eval import question_table  # noqa: E402

RAW = "results/coco2017_custom/raw"
TAGS = ["qwen3b", "qwen7b", "internvl8b"]
SEEDS = [1, 2, 3]
NBOOT = 30


def rd(path):
    return pd.read_csv(path).drop_duplicates("qid").set_index("qid")


def fam_auc(Q, s, fam):
    d = Q[(Q.family == fam) & Q.index.isin(s.index)]
    v = s.loc[d.index]
    return auc(v[d.yes].to_numpy(float), v[~d.yes].to_numpy(float))


rows = []
for tag in TAGS:
    for seed in SEEDS:
        Q = question_table(seed, "val")
        m2 = rd(f"{RAW}/m2/coco2017_s{seed}_m2_post_val_{tag}.csv")
        lst = m2.m_list.map(json.loads)
        m1 = rd(f"{RAW}/m1/coco2017_s{seed}_m1_agg_val_{tag}.csv")
        cand = {
            "바닐라": rd(f"{RAW}/vanilla/coco2017_s{seed}_e1_val_{tag}.csv").m,
            "b (기존 학생)": rd(f"{RAW}/b/coco2017_s{seed}_B_e1_val_{tag}_both.csv").m,
            "T: m2-min (b의 teacher)": lst.map(min),
            "T: m2-mean": lst.map(np.mean),
            "T: m1-min": m1.m_min,
        }
        ex_cand = {"바닐라": cand["바닐라"], "b (기존 학생)": cand["b (기존 학생)"],
                   "T: m2-max": lst.map(max), "T: m1-max": m1.m_max}
        single = pd.read_csv(f"{RAW}/m1/coco2017_s{seed}_m1_single_val_{tag}.csv")
        ev = single.drop_duplicates("key").set_index("key")["m"]
        for fam, cd in (("forall", cand), ("exists", ex_cand)):
            d0 = Q[Q.family == fam]
            keys = [[f"{c.replace(' ', '_')}|{i}" for i in ids] for c, ids in zip(d0.cls, d0.image_ids)]
            ok = np.array([all(k in ev.index for k in ks) for ks in keys])
            d = d0[ok]
            E = [ev.loc[ks].to_numpy(float) for ks, o in zip(keys, ok) if o]
            esd = float(np.concatenate(E).std())
            for name, s in cd.items():
                s = s.astype(float)
                _, best, lo, hi = fit_beta(s.loc[d.index].to_numpy(float), E, d.N.to_numpy(), nboot=NBOOT)
                rows.append(dict(tag=tag, seed=seed, fam=fam, method=name, auc=fam_auc(Q, s, fam),
                                 beta=best * esd, lo=lo * esd, hi=hi * esd))
        print(f"done {tag} s{seed}", flush=True)

R = pd.DataFrame(rows)
R.to_csv(sys.argv[1] if len(sys.argv) > 1 else "teacher_check_val.csv", index=False)
agg = R.groupby(["fam", "tag", "method"], sort=False).agg(auc=("auc", "mean"), auc_sd=("auc", "std"),
                                                          beta=("beta", "mean"), beta_lo=("lo", "mean"),
                                                          beta_hi=("hi", "mean")).round(3)
print(agg.to_string())

# train: 학생이 실제로 볼 teacher 점수의 ∀ AUC
print("\n[train] teacher 점수의 ∀ AUC (seed 평균)")
tr = []
for tag in TAGS:
    for seed in SEEDS:
        T = pd.read_csv(f"{RAW}/teacher/coco2017_s{seed}_teacher_{tag}.csv")
        T = T[T.qtype.str.startswith("forall")]
        L = T.m_list.map(json.loads)
        y = T.answer.eq("Yes").to_numpy()
        for name, s in (("m2-min", L.map(min)), ("m2-mean", L.map(np.mean)), ("바닐라(m_full)", T.m_full)):
            s = s.to_numpy(float)
            tr.append(dict(tag=tag, seed=seed, method=name, auc=auc(s[y], s[~y])))
print(pd.DataFrame(tr).groupby(["tag", "method"], sort=False).auc.agg(["mean", "std"]).round(3).to_string())
