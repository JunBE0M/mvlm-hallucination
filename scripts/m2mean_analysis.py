"""docs/m2mean_repro.md 분석 (실행 전 작성 2026-12-03). 레포 루트에서: python <이 파일>"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.bench_mih import auc  # noqa: E402

OUT = os.environ.get("OUT", "results/coco2017_custom/analysis/m2mean_repro")
os.makedirs(OUT, exist_ok=True)
R = "results/coco2017_custom/raw"
MODELS = {"qwen7b": "Qwen2.5-VL-7B", "qwen3b": "Qwen2.5-VL-3B", "internvl8b": "InternVL3-8B"}
NB = 2000
rng = np.random.default_rng(0)
L = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    L.append(s)


def rd(p):
    return pd.read_csv(p).drop_duplicates("qid").set_index("qid")["m"].astype(float)


def gamma_of(P, Ns=(2, 4, 6, 8)):
    y = np.log([max(P[P.N == n].delta.mean(), 1e-6) for n in Ns])
    return -np.polyfit(np.log(Ns), y, 1)[0]


rows = []
for T, nm in MODELS.items():
    for S in (1, 2, 3):
        pb, pm = f"{R}/b/coco2017_s{S}_B_e1_test_{T}_both.csv", f"{R}/b/coco2017_s{S}_B_e1_test_{T}_both_m2mean.csv"
        if not (os.path.exists(pb) and os.path.exists(pm)):
            say(f"[없음] {nm} seed {S}")
            continue
        Q = pd.DataFrame([json.loads(l) for l in open(f"data/splits/coco2017_seed{S}/test.jsonl")]).set_index("qid")
        F = Q[Q.qtype.str.startswith("forall")].copy()
        M = {"b": rd(pb), "M2-Mean": rd(pm), "바닐라": rd(f"{R}/vanilla/coco2017_s{S}_e1_test_{T}.csv")}
        X = {k: v.reindex(F.index).to_numpy(float) for k, v in M.items()}
        y = (F.answer == "Yes").to_numpy()
        codes, u = pd.factorize(F.pair_id)
        idx = [np.flatnonzero(codes == k) for k in range(len(u))]
        res = [np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))]) for _ in range(NB)]
        d = auc(X["b"], y) - auc(X["M2-Mean"], y)
        bs = [auc(X["b"][i], y[i]) - auc(X["M2-Mean"][i], y[i]) for i in res]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        # γ (최소 쌍 Δ)
        g = {}
        for k in M:
            F["m"] = X[k]
            P = F.pivot_table(index=["pair_id", "N"], columns="qtype", values="m").dropna().reset_index()
            P["delta"] = P.forall_yes - P.forall_no
            gb = [gamma_of(pd.concat([P[P.N == n].sample(frac=1, replace=True, random_state=int(rng.integers(1e9))) for n in (2, 4, 6, 8)]))
                  for _ in range(500)]
            g[k] = (gamma_of(P), *np.percentile(gb, [2.5, 97.5]))
        # min_O 추가 ΔR² (mean_check T2, E = m1)
        s1 = pd.read_csv(f"{R}/m1/coco2017_s{S}_m1_single_test_{T}.csv").drop_duplicates(["cls", "image_id"]).set_index(["cls", "image_id"])["m"]
        dmin = {}
        for k in ("b", "M2-Mean", "바닐라"):
            F["m"] = X[k]
            pr = []
            for pid, gp in F.groupby("pair_id"):
                if len(gp) != 2:
                    continue
                yy, nn = gp[gp.answer == "Yes"].iloc[0], gp[gp.answer == "No"].iloc[0]
                j = nn.absent_positions[0]
                Ey = np.array([s1[(yy.cls, i)] for i in yy.image_ids])
                En = np.array([s1[(nn.cls, i)] for i in nn.image_ids])
                pr.append(dict(delta=yy.m - nn.m, x=(Ey[j] - En[j]) / yy.N, minO=np.delete(Ey, j).min()))
            Pp = pd.DataFrame(pr)
            def r2(cols):
                Xm = np.column_stack([np.ones(len(Pp))] + [Pp[c].to_numpy() for c in cols])
                coef, *_ = np.linalg.lstsq(Xm, Pp.delta.to_numpy(), rcond=None)
                res_ = Pp.delta.to_numpy() - Xm @ coef
                return 1 - res_.var() / Pp.delta.var(ddof=0)
            dmin[k] = r2(["x", "minO"]) - r2(["x"])
        rows.append(dict(모델=nm, seed=S, AUC_b=auc(X["b"], y), AUC_M2Mean=auc(X["M2-Mean"], y), AUC_바닐라=auc(X["바닐라"], y),
                         d=d, d_lo=lo, d_hi=hi, g_b=g["b"][0], g_M2Mean=g["M2-Mean"][0], g_바닐라=g["바닐라"][0],
                         g_b_ci=f"[{g['b'][1]:.2f}, {g['b'][2]:.2f}]", g_M2Mean_ci=f"[{g['M2-Mean'][1]:.2f}, {g['M2-Mean'][2]:.2f}]",
                         dminO_b=dmin["b"], dminO_M2Mean=dmin["M2-Mean"], dminO_바닐라=dmin["바닐라"]))
        print(nm, S, "done", file=sys.stderr)
D = pd.DataFrame(rows)
D.to_csv(f"{OUT}/cells.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
say("######## 칸별 (∀, test): AUC, b − M2-Mean [95% CI], γ (N=2–8), min_O 추가 ΔR² (E = m1)")
show = D.assign(**{"b − M2-Mean": [f"{r.d:+.3f} [{r.d_lo:+.3f}, {r.d_hi:+.3f}]" for r in D.itertuples()]})
say(show[["모델", "seed", "AUC_바닐라", "AUC_M2Mean", "AUC_b", "b − M2-Mean", "g_바닐라", "g_M2Mean", "g_M2Mean_ci", "g_b", "g_b_ci",
          "dminO_바닐라", "dminO_M2Mean", "dminO_b"]].round(3).to_string(index=False))
n = len(D)
say(f"\n######## 사전 예측 판정 (칸 {n}개)")
c57 = int((D.d_lo > 0).sum())
say(f"P57 b − M2-Mean CI 하한 > 0: {c57}/{n}칸 -> {'맞음' if c57 >= 8 else '틀림'} (기준 8칸 이상)")
c58 = int((D.g_b < D.g_M2Mean).sum())
say(f"P58 γ(b) < γ(M2-Mean): {c58}/{n}칸 -> {'맞음' if c58 >= 8 else '틀림'}")
c59 = int(((D.g_M2Mean - D.g_바닐라).abs() <= 0.3).sum())
say(f"P59 |γ(M2-Mean) − γ(바닐라)| ≤ 0.3: {c59}/{n}칸 -> {'맞음' if c59 >= 7 else '틀림'} (기준 7칸 이상)")
c60 = int((D.dminO_M2Mean < D.dminO_b).sum())
say(f"P60 min_O ΔR² M2-Mean < b: {c60}/{n}칸 -> {'맞음' if c60 >= 8 else '틀림'}")
mm = D.groupby("모델").d.mean()
say("P61 모델별 b − M2-Mean 평균:", mm.round(3).to_dict(), "->", "맞음" if mm.idxmin() == "Qwen2.5-VL-3B" else "틀림")
open(f"{OUT}/report.txt", "w").write("\n".join(L))
