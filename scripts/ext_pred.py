"""P34–P40 판정용 추가 짝지은 차이 (묶음 단위 재추출 2000회). 저장소 루트에서: python <이 파일>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src import bench_common as BC  # noqa: E402
from src import bench_mih as BM  # noqa: E402
from src import bench_vhs as BV  # noqa: E402
import json  # noqa: E402

NB = 2000


def rj(p):
    return [json.loads(l) for l in open(p)]


def auc(x, y):
    return BM.auc(x, y)


def boot(Q, M, stat, nb=NB, seed=1):
    """stat(Q 부분 인덱스, M) -> float. 묶음 단위로 전체 Q 를 다시 뽑는다."""
    rng = np.random.default_rng(seed)
    res = BC.cluster_resamples(Q.cluster.to_numpy(), nb, rng)
    pt = stat(np.arange(len(Q)))
    bs = np.array([stat(i) for i in res])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return pt, lo, hi


def fmt(t):
    pt, lo, hi = t
    star = "*" if (lo > 0 or hi < 0) else ""
    return f"{pt:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}"


# ---------- VHs
Qv = pd.DataFrame(rj("data/vhs/quant.jsonl")).set_index("qid")
extra = {"m1-규칙": BV.m1_scores(pd.read_csv("results/vhs/raw/vhs_m1_single_qwen7b.csv"), Qv)}
Mv = BC.find_methods("results/vhs/raw", "qwen7b", "vhs", extra)
Xv = {k: s.reindex(Qv.index).to_numpy(float) for k, s in Mv.items()}
yv = (Qv.answer == "Yes").to_numpy()
fam, N = Qv.family.to_numpy(), Qv.N.to_numpy()


def sub_auc(k, i, f, n=None):
    m = (fam[i] == f) & ((N[i] == n) if n else True)
    return auc(Xv[k][i][m], yv[i][m])


print("== VHs")
for k in ("바닐라", "M1-Min 학생", "m1-규칙", "CE SFT", "GT 학생"):
    d_fa = boot(Qv, Mv, lambda i: sub_auc(k, i, "forall", 5) - sub_auc(k, i, "forall", 20))
    d_ex = boot(Qv, Mv, lambda i: sub_auc(k, i, "exists", 5) - sub_auc(k, i, "exists", 20))
    dd = boot(Qv, Mv, lambda i: (sub_auc(k, i, "forall", 5) - sub_auc(k, i, "forall", 20))
              - (sub_auc(k, i, "exists", 5) - sub_auc(k, i, "exists", 20)))
    print(f"P34 {k}: ∀ 하락(N5−N20) {fmt(d_fa)} | ∃ 하락 {fmt(d_ex)} | ∀ 하락 − ∃ 하락 {fmt(dd)}")
for a, b in (("M1-Min 학생", "M1-Mean 학생"), ("M2-Min 학생 (b)", "M2-Mean 학생"), ("CE SFT", "M1-Min 학생"),
             ("GT 학생", "M1-Min 학생"), ("M1-Min 학생", "M2-Min 학생 (b)")):
    for f in ("forall", "exists"):
        print(f"{a} − {b} [{f}_all]: {fmt(boot(Qv, Mv, lambda i: sub_auc(a, i, f) - sub_auc(b, i, f)))}")
# P36 보조: ∀ 정답 Yes 문항 점수 중앙값 차이 (임계값 없이)
fy = (fam == "forall") & yv
print("P36 ∀ 정답 Yes 문항 m>0 비율: 바닐라 %.3f, M1-Min %.3f; 중앙값 바닐라 %+.2f, M1-Min %+.2f"
      % ((Xv["바닐라"][fy] > 0).mean(), (Xv["M1-Min 학생"][fy] > 0).mean(),
         np.median(Xv["바닐라"][fy]), np.median(Xv["M1-Min 학생"][fy])))
print("P36 짝지은 적중 차이 (M1-Min − 바닐라, ∀ 정답 Yes):",
      fmt(boot(Qv, Mv, lambda i: ((Xv["M1-Min 학생"][i] > 0) & (fam[i] == "forall") & yv[i]).sum() / max(((fam[i] == "forall") & yv[i]).sum(), 1)
               - ((Xv["바닐라"][i] > 0) & (fam[i] == "forall") & yv[i]).sum() / max(((fam[i] == "forall") & yv[i]).sum(), 1))))

# ---------- LIVE
Ql = pd.DataFrame(rj("data/live/quant.jsonl")).set_index("qid")
Ml = BC.find_methods("results/live/raw", "qwen7b", "live")
Xl = {k: s.reindex(Ql.index).to_numpy(float) for k, s in Ml.items()}
yl = (Ql.answer == "Yes").to_numpy()
fl = Ql.family.to_numpy()


def l_auc(k, i, f):
    m = fl[i] == f
    return auc(Xl[k][i][m], yl[i][m])


def l_bacc(k, i, f):
    m = fl[i] == f
    return BM.metrics(Xl[k][i][m], yl[i][m])["bacc"]


print("\n== LIVE")
print("P38 바닐라 ∀ AUC − ∃ AUC:", fmt(boot(Ql, Ml, lambda i: l_auc("바닐라", i, "forall") - l_auc("바닐라", i, "exists"))))
for a, b in (("M1-Min 학생", "M1-Mean 학생"), ("M2-Min 학생 (b)", "M2-Mean 학생")):
    for f in ("forall", "exists"):
        print(f"{a} − {b} [{f}] AUC {fmt(boot(Ql, Ml, lambda i: l_auc(a, i, f) - l_auc(b, i, f)))}"
              f" | 균형 정확도 {fmt(boot(Ql, Ml, lambda i: l_bacc(a, i, f) - l_bacc(b, i, f)))}")
for k in Ml:
    if k == "바닐라":
        continue
    print(f"P40 한 장 AUC {k} − 바닐라: {fmt(boot(Ql, Ml, lambda i: l_auc(k, i, 'single') - l_auc('바닐라', i, 'single')))}")
