"""docs/extn_repro.md 분석 (P68–P74). 새 칸의 큰 N·처음 보는 클래스 결과를 보기 전에 작성 (2026-12-03 22:00 한국시간).
레포 루트에서: .venv/bin/python <이 파일>
  - ∀ AUC (95% CI), 짝지은 차이 b − M2-Mean 학생: pair_id 묶음 재추출 2,000회 (m2mean_analysis.py 와 같은 방식)
  - γ: 최소 쌍 Δ 의 log 평균 대 log N 기울기(부호 반대). N = 2–8 (test), N = 2–14 (test + test_extN). scripts/delta_gamma_beta.py 와 같은 방식
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

OUT = os.environ.get("OUT", "results/coco2017_custom/analysis/extn_repro")
os.makedirs(OUT, exist_ok=True)
R = "results/coco2017_custom/raw"
MODELS = {"qwen7b": "Qwen2.5-VL-7B", "qwen3b": "Qwen2.5-VL-3B", "internvl8b": "InternVL3-8B"}
SPLITS = {"test": "test", "test_extN": "큰 N", "test_unseen": "처음 보는 클래스"}
METHODS = ("바닐라", "M2-Mean", "b")
NB, NBG = 2000, 1000
rng = np.random.default_rng(0)
L = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    L.append(s)


def auc(score, yes) -> float:      # src/bench_mih.py 의 auc 와 같은 식
    score, yes = np.asarray(score, float), np.asarray(yes, bool)
    n1, n0 = int(yes.sum()), int((~yes).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[yes].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def paths(S, T, sp):
    return {"바닐라": f"{R}/vanilla/coco2017_s{S}_e1_{sp}_{T}.csv",
            "M2-Mean": f"{R}/b/coco2017_s{S}_B_e1_{sp}_{T}_both_m2mean.csv",
            "b": f"{R}/b/coco2017_s{S}_B_e1_{sp}_{T}_both.csv"}


def load(S, T, sp):
    """반환: (∀ 문항 표, {방법: 점수}) 또는 (None, 이유)"""
    P = paths(S, T, sp)
    miss = [p for p in P.values() if not os.path.exists(p)]
    if miss:
        return None, "파일 없음 " + ", ".join(os.path.basename(p) for p in miss)
    Q = pd.DataFrame([json.loads(l) for l in open(f"data/splits/coco2017_seed{S}/{sp}.jsonl")]).set_index("qid")
    F = Q[Q.qtype.str.startswith("forall")].copy()
    X = {}
    for k, p in P.items():
        m = pd.read_csv(p).drop_duplicates("qid").set_index("qid")["m"].astype(float)
        X[k] = m.reindex(F.index).to_numpy(float)
        if np.isnan(X[k]).any():
            return None, f"{os.path.basename(p)} 에 빠진 문항 {int(np.isnan(X[k]).sum())}개"
    return F, X


def auc_boot(F, X):
    y = (F.answer == "Yes").to_numpy()
    codes, u = pd.factorize(F.pair_id)
    idx = [np.flatnonzero(codes == k) for k in range(len(u))]
    res = [np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))]) for _ in range(NB)]
    out = {}
    B = {k: np.array([auc(X[k][i], y[i]) for i in res]) for k in METHODS}
    for k in METHODS:
        out[k] = (auc(X[k], y), *np.percentile(B[k], [2.5, 97.5]))
    out["d"] = (out["b"][0] - out["M2-Mean"][0], *np.percentile(B["b"] - B["M2-Mean"], [2.5, 97.5]))
    return out


def deltas(F, x):
    d = F.assign(m=x)
    P = d.pivot_table(index=["pair_id", "N"], columns="qtype", values="m").dropna().reset_index()
    P["delta"] = P.forall_yes - P.forall_no
    return {int(n): P[P.N == n].delta.to_numpy() for n in sorted(P.N.unique())}


def gamma(groups, Ns):
    y = np.log([max(groups[n].mean(), 1e-6) for n in Ns])
    return -np.polyfit(np.log(Ns), y, 1)[0]


def gamma_ci(groups, Ns):
    bs = [gamma({n: rng.choice(groups[n], len(groups[n])) for n in Ns}, Ns) for _ in range(NBG)]
    return (gamma(groups, Ns), *np.percentile(bs, [2.5, 97.5]))


rows = []
for T, nm in MODELS.items():
    for S in (1, 2, 3):
        D = {}
        for sp in SPLITS:
            F, X = load(S, T, sp)
            if F is None:
                say(f"[빠짐] {nm} seed {S} {sp}: {X}")
                D = None
                break
            D[sp] = (F, X)
        if D is None:
            continue
        r = dict(모델=nm, seed=S, 새칸=not (T == "qwen7b" and S == 1))
        for sp in SPLITS:
            a = auc_boot(*D[sp])
            for k in METHODS:
                r[f"auc_{sp}_{k}"], r[f"auc_{sp}_{k}_lo"], r[f"auc_{sp}_{k}_hi"] = a[k]
            r[f"d_{sp}"], r[f"d_{sp}_lo"], r[f"d_{sp}_hi"] = a["d"]
        for k in METHODS:
            g = deltas(D["test"][0], D["test"][1][k])
            g.update(deltas(D["test_extN"][0], D["test_extN"][1][k]))
            r[f"g28_{k}"], r[f"g28_{k}_lo"], r[f"g28_{k}_hi"] = gamma_ci(g, [2, 4, 6, 8])
            r[f"g214_{k}"], r[f"g214_{k}_lo"], r[f"g214_{k}_hi"] = gamma_ci(g, sorted(g))
            r[f"Ns_{k}"] = " ".join(str(n) for n in sorted(g))
            for n in sorted(g):
                r[f"delta_N{n}_{k}"] = g[n].mean()
        rows.append(r)
        print(nm, S, "done", file=sys.stderr)

D = pd.DataFrame(rows)
D.to_csv(f"{OUT}/cells.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
n = len(D)
if n == 0:
    say("칸이 없음")
    sys.exit(1)


def ci(r, c, sign=False):
    f = "{:+.3f} [{:+.3f}, {:+.3f}]" if sign else "{:.3f} [{:.3f}, {:.3f}]"
    return f.format(r[c], r[c + "_lo"], r[c + "_hi"])


for sp, ko in SPLITS.items():
    say(f"\n######## ∀ AUC [95% CI] — {ko} ({sp})")
    T_ = pd.DataFrame([{"모델": r["모델"], "seed": r["seed"], **{k: ci(r, f"auc_{sp}_{k}") for k in METHODS},
                        "b − M2-Mean": ci(r, f"d_{sp}", True)} for _, r in D.iterrows()])
    say(T_.to_string(index=False))
say("\n######## γ [95% CI]: N = 2–8 (test), N = 2–14 (test + 큰 N)")
T_ = pd.DataFrame([{"모델": r["모델"], "seed": r["seed"], **{f"γ(2–8) {k}": ci(r, f"g28_{k}").replace("0.", ".") for k in METHODS},
                    **{f"γ(2–14) {k}": ci(r, f"g214_{k}").replace("0.", ".") for k in METHODS}} for _, r in D.iterrows()])
say(T_.to_string(index=False))
say("\n######## N별 평균 Δ")
dc = [c for c in D.columns if c.startswith("delta_N")]
say(D[["모델", "seed"] + sorted(dc, key=lambda c: (c.split("_")[2], int(c.split("_")[1][1:])))].round(2).to_string(index=False))

say(f"\n######## 사전 예측 판정 (칸 {n}개, 새 칸 {int(D.새칸.sum())}개)")
c = int((D.d_test_extN_lo > 0).sum())
say(f"P68 큰 N: b − M2-Mean CI 하한 > 0: {c}/{n}칸 -> {'맞음' if c >= 8 else '틀림'} (기준 8칸 이상)")
c = int((D.d_test_unseen_lo > 0).sum())
say(f"P69 처음 보는 클래스: b − M2-Mean CI 하한 > 0: {c}/{n}칸 -> {'맞음' if c >= 8 else '틀림'} (기준 8칸 이상)")
c = int((D.d_test_extN > D.d_test).sum())
say(f"P70 차이가 test 보다 큰 N 에서 큼: {c}/{n}칸 -> {'맞음' if c >= 7 else '틀림'} (기준 7칸 이상)")
c = int((D["auc_test_extN_M2-Mean"] < D["auc_test_extN_바닐라"] + 0.08).sum())
say(f"P71 큰 N: M2-Mean < 바닐라 + .08: {c}/{n}칸 -> {'맞음' if c >= 7 else '틀림'} (기준 7칸 이상)")
c1 = int((D.g214_b < D["g214_M2-Mean"]).sum())
c2 = int(((D["g214_M2-Mean"] - D["g214_바닐라"]).abs() <= 0.3).sum())
say(f"P72 γ(2–14): b < M2-Mean {c1}/{n}칸 (기준 8), |M2-Mean − 바닐라| ≤ 0.3 {c2}/{n}칸 (기준 7) -> "
    f"{'맞음' if c1 >= 8 and c2 >= 7 else '틀림'}")
mm = D.groupby("모델").d_test_extN.mean()
say("P73 (확신 낮음) 큰 N 의 b − M2-Mean, 모델별 seed 평균:", mm.round(3).to_dict(), "->",
    "맞음" if mm.idxmin() == "Qwen2.5-VL-3B" else "틀림")
N_ = D[D.새칸]
c1 = int((N_["auc_test_extN_바닐라"] < N_["auc_test_바닐라"]).sum())
c2 = int(((N_["g214_바닐라"] - N_["g28_바닐라"]).abs() <= 0.3).sum())
say(f"P74 바닐라 (새 칸 {len(N_)}개): 큰 N AUC < test AUC {c1}/{len(N_)}칸 (기준 모두), |γ(2–14) − γ(2–8)| ≤ 0.3 {c2}/{len(N_)}칸 (기준 6) -> "
    f"{'맞음' if c1 == len(N_) and c2 >= 6 else '틀림'}")
open(f"{OUT}/report.txt", "w").write("\n".join(L) + "\n")
