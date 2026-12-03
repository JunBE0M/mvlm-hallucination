"""사후 분석: CE SFT · GT 학생 · M1-Min 학생의 순서가 데이터 조건에 따라 달라지는가. 저장소 루트에서 실행."""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src import bench_common as BC  # noqa: E402
from src import bench_mih as BM  # noqa: E402

NB = 2000
P = [("CE SFT", "GT 학생"), ("M1-Min 학생", "GT 학생"), ("CE SFT", "M1-Min 학생")]


def rj(p):
    return [json.loads(l) for l in open(p)]


def fmt(pt, bs):
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return f"{pt:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("*" if lo > 0 or hi < 0 else "")


def paired(X, y, idx_sets, a, b, mask):
    pt = BM.auc(X[a][mask], y[mask]) - BM.auc(X[b][mask], y[mask])
    bs = []
    for i in idx_sets:
        m = mask[i]
        bs.append(BM.auc(X[a][i][m], y[i][m]) - BM.auc(X[b][i][m], y[i][m]))
    return fmt(pt, np.array(bs))


# ---------- Visual Haystacks
Q = pd.DataFrame(rj("data/vhs/quant.jsonl")).set_index("qid")
M = BC.find_methods("results/vhs/raw", "qwen7b", "vhs")
X = {k: s.reindex(Q.index).to_numpy(float) for k, s in M.items()}
y = (Q.answer == "Yes").to_numpy()
fam, N = Q.family.to_numpy(), Q.N.to_numpy()
res = BC.cluster_resamples(Q.cluster.to_numpy(), NB, np.random.default_rng(7))
print("== VHs AUC 차이 (묶음 재추출)")
for f in ("forall", "exists"):
    for n in (5, 10, 20, None):
        mk = (fam == f) & ((N == n) if n else True)
        print(f"{f} N={n or '합'}: " + " | ".join(f"{a} − {b} {paired(X, y, res, a, b, mk)}" for a, b in P))

# ∀ 정답 No 의 반례 구조: 기준 사진 수와 그중 대상이 있는 수
anc = Q.anchor_positions.map(len).to_numpy()
hit = np.array([len(set(a) & set(p)) for a, p in zip(Q.anchor_positions, Q.present_positions)])
fa = fam == "forall"
print("\n∀ 정답 No 유형별 (정답 Yes 는 같은 N 묶음 전체와 비교)")
for lab, sel in (("기준 2장 중 0장", (anc == 2) & (hit == 0)), ("기준 3장 중 0장", (anc == 3) & (hit == 0)),
                 ("기준 3장 중 1장", (anc == 3) & (hit == 1))):
    mk = fa & (y | sel)
    print(f"  {lab} (No {int((fa & ~y & sel).sum())}): AUC " + ", ".join(f"{k} {BM.auc(X[k][mk], y[mk]):.3f}" for k in ("바닐라", "GT 학생", "M1-Min 학생", "CE SFT"))
          + " | CE − M1-Min " + paired(X, y, res, "CE SFT", "M1-Min 학생", mk))
# 방해 사진(기준 물체 없는 사진) 중 대상이 없는 수 (∀ 정답 Yes 에서 '모든 사진에 min' 을 적용하면 틀리게 되는 사진)
dis_noT = np.array([len(set(range(n)) - set(a) - set(p)) for n, a, p in zip(N, Q.anchor_positions, Q.present_positions)])
print("\n∀ 정답 Yes 문항: 대상이 없는 방해 사진 수 구간별 점수 중앙값")
for lo, hi in ((0, 0), (1, 3), (4, 99)):
    sel = fa & y & (dis_noT >= lo) & (dis_noT <= hi)
    print(f"  {lo}–{hi}장 (n={int(sel.sum())}): " + ", ".join(f"{k} {np.median(X[k][sel]):+.2f}" for k in ("바닐라", "GT 학생", "M1-Min 학생", "CE SFT")))

# ---------- MIHBench (같은 문항 재추출, 정답별 층화)
Qm = BM.load_questions("data/mih/existence.jsonl")
Mm = BM.find_methods("results/mihbench/raw", "qwen7b")
Xm = {k: s.reindex(Qm.index).to_numpy(float) for k, s in Mm.items()}
ym = (Qm.answer == "Yes").to_numpy()
rng = np.random.default_rng(7)
print("\n== MIHBench AUC 차이 (문항 재추출, 정답별 층화)")
for s in ("official", "label_consistent", "single_cx"):
    mk = np.ones(len(Qm), bool) if s == "official" else Qm[s].astype(bool).to_numpy()
    idx = np.flatnonzero(mk)
    yi = ym[idx]
    rs = [np.concatenate([rng.choice(idx[yi], yi.sum()), rng.choice(idx[~yi], (~yi).sum())]) for _ in range(NB)]
    full = np.ones(len(Qm), bool)
    out = []
    for a, b in P:
        pt = BM.auc(Xm[a][mk], ym[mk]) - BM.auc(Xm[b][mk], ym[mk])
        bs = np.array([BM.auc(Xm[a][i], ym[i]) - BM.auc(Xm[b][i], ym[i]) for i in rs])
        out.append(f"{a} − {b} {fmt(pt, bs)}")
    print(f"{s}: " + " | ".join(out))
for sp in ("random", "popular", "adversarial"):
    mk = (Qm.mih_split == sp).to_numpy() & Qm.label_consistent.astype(bool).to_numpy()
    print(f"  label_consistent·{sp}: " + ", ".join(f"{k} {BM.auc(Xm[k][mk], ym[mk]):.3f}" for k in ("바닐라", "GT 학생", "M1-Min 학생", "CE SFT")))
