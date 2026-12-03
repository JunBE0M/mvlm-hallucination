"""데이터 간 ∀ AUC 요약표와 짝지은 차이 (사후). 저장소 루트에서 실행.
재추출: 우리 COCO = pair_id 묶음, MIHBench = 정답별 층화 문항, VHs·LIVE = 각 벤치마크의 묶음. 2,000회."""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src import bench_common as BC  # noqa: E402
from src import bench_mih as BM  # noqa: E402

NB = 2000
R = "results/coco2017_custom/raw"
CK = {"단일 SFT (문항 수 일치)": "single_cnt", "단일 SFT (노출 일치)": "single_exp", "M2-Mean 학생": "both_m2mean",
      "M1-Mean 학생": "both_m1mean", "M2-Min 학생 (b)": "both", "M1-Min 학생": "both_m1min", "GT 학생": "both_gt", "CE SFT": "ce"}
PAIRS = [("CE SFT", "M1-Min 학생"), ("M1-Min 학생", "GT 학생"), ("CE SFT", "GT 학생"),
         ("M1-Min 학생", "M1-Mean 학생"), ("M2-Min 학생 (b)", "M2-Mean 학생")]


def rj(p):
    return [json.loads(l) for l in open(p)]


def coco(split, fam="forall"):
    sfx = {"test": "test", "extN": "test_extN", "unseen": "test_unseen"}[split]
    M = {"바닐라": f"{R}/vanilla/coco2017_s1_e1_{sfx}_qwen7b.csv"}
    if split == "test":
        M.update({"DAB α=0.1": f"{R}/dab/coco2017_s1_dab_a0.1_test_qwen7b.csv", "DAB α=0.5": f"{R}/dab/coco2017_s1_dab_a0.5_test_qwen7b.csv",
                  "m1-규칙": f"{R}/m1/coco2017_s1_m1_agg_test_qwen7b.csv"})
    M.update({k: f"{R}/b/coco2017_s1_B_e1_{sfx}_qwen7b_{v}.csv" for k, v in CK.items()})
    base = pd.read_csv(M["바닐라"]).drop_duplicates("qid").set_index("qid")
    base = base[base.qtype.str.startswith(fam)]
    X = {k: pd.read_csv(p).drop_duplicates("qid").set_index("qid")["m"].reindex(base.index).to_numpy(float) for k, p in M.items()}
    return X, (base.answer == "Yes").to_numpy(), BC.cluster_resamples(base.pair_id.fillna(pd.Series(base.index, index=base.index)).to_numpy(), NB, np.random.default_rng(11))


def mih(sub, fam="forall"):
    Q = BM.load_questions("data/mih/existence.jsonl")
    if sub != "official":
        Q = Q[Q[sub].astype(bool)]
    Mm = BM.find_methods("results/mihbench/raw", "qwen7b")
    X = {("m1-규칙" if k == "m1-min" else k): s.reindex(Q.index).to_numpy(float) for k, s in Mm.items()}
    y = (Q.answer == "Yes").to_numpy()
    rng = np.random.default_rng(11)
    iy, inn = np.flatnonzero(y), np.flatnonzero(~y)
    return X, y, [np.concatenate([rng.choice(iy, len(iy)), rng.choice(inn, len(inn))]) for _ in range(NB)]


def vhs(n, fam="forall"):
    from src import bench_vhs as BV
    Q = pd.DataFrame(rj("data/vhs/quant.jsonl")).set_index("qid")
    extra = {"m1-규칙": BV.m1_scores(pd.read_csv("results/vhs/raw/vhs_m1_single_qwen7b.csv"), Q)}
    M = BC.find_methods("results/vhs/raw", "qwen7b", "vhs", extra)
    Q = Q[(Q.family == fam) & ((Q.N == n) if n else True)]
    X = {k: s.reindex(Q.index).to_numpy(float) for k, s in M.items()}
    return X, (Q.answer == "Yes").to_numpy(), BC.cluster_resamples(Q.cluster.to_numpy(), NB, np.random.default_rng(11))


def live():
    Q = pd.DataFrame(rj("data/live/quant.jsonl")).set_index("qid")
    M = BC.find_methods("results/live/raw", "qwen7b", "live")
    Q = Q[Q.family == "forall"]
    X = {k: s.reindex(Q.index).to_numpy(float) for k, s in M.items()}
    return X, (Q.answer == "Yes").to_numpy(), BC.cluster_resamples(Q.cluster.to_numpy(), NB, np.random.default_rng(11))


FAM = sys.argv[1] if len(sys.argv) > 1 else "forall"
if FAM == "forall":
    COLS = [("우리 test", lambda: coco("test")), ("우리 큰 N", lambda: coco("extN")), ("처음 보는 클래스", lambda: coco("unseen")),
            ("MIH official", lambda: mih("official")), ("MIH label_consistent", lambda: mih("label_consistent")),
            ("MIH single_cx", lambda: mih("single_cx")),
            ("VHs N=5", lambda: vhs(5)), ("VHs N=10", lambda: vhs(10)), ("VHs N=20", lambda: vhs(20)), ("VHs 합", lambda: vhs(None))]
else:
    COLS = [("우리 test", lambda: coco("test", "exists")), ("우리 큰 N", lambda: coco("extN", "exists")),
            ("처음 보는 클래스", lambda: coco("unseen", "exists")),
            ("VHs N=5", lambda: vhs(5, "exists")), ("VHs N=10", lambda: vhs(10, "exists")), ("VHs N=20", lambda: vhs(20, "exists")),
            ("VHs 합", lambda: vhs(None, "exists"))]
rows_auc, rows_d = {}, {}
for c, f in COLS:
    X, y, rs = f()
    print(c, "문항", len(y), "Yes", int(y.sum()), file=sys.stderr)
    rows_auc[c] = {k: BM.auc(x, y) for k, x in X.items()}
    for a, b in PAIRS:
        pt = BM.auc(X[a], y) - BM.auc(X[b], y)
        bs = np.array([BM.auc(X[a][i], y[i]) - BM.auc(X[b][i], y[i]) for i in rs])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows_d.setdefault(f"{a} − {b}", {})[c] = (pt, lo, hi)
    print(c, "done", file=sys.stderr)
A = pd.DataFrame(rows_auc)
print(A.round(3).to_string())
for k, d in rows_d.items():
    print(k, " | ".join(f"{c}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''}" for c, (pt, lo, hi) in d.items()))
