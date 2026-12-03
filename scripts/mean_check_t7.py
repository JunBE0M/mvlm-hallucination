"""docs/mean_check.md T7 보상 검증. 레포 루트에서 실행. mean_check.py 의 load 를 그대로 쓴다."""
import os
import sys

import numpy as np
import pandas as pd

OUT = os.environ.get("OUT", "results/coco2017_custom/analysis/mean_check")
os.makedirs(OUT, exist_ok=True)
sys.argv = ["x"]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mean_check.py")).read().split("# ------------------------------------------------------------------ 자료")[0]   # 정의부만
ns = {"__name__": "mean_check_defs"}
exec(compile(src, "mean_check_defs", "exec"), ns)
load, MODELS, M2_MODELS, MNAME, SEEDS, ols_r2, boot_idx, ci = (ns[k] for k in
    ("load", "MODELS", "M2_MODELS", "MNAME", "SEEDS", "ols_r2", "boot_idx", "ci"))
L = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    L.append(s)


def fit(D, mcol):
    y = D[mcol].to_numpy(float)
    ecx = np.array([e[p[0]] for e, p in zip(D.E, D.absent_positions)], float)
    eo = np.array([np.mean(np.delete(np.array(e, float), p[0])) for e, p in zip(D.E, D.absent_positions)])
    _, coef = ols_r2(y, [ecx, eo], D.seed.astype(str).to_numpy())
    return coef[-2], coef[-1]


rng = np.random.default_rng(0)
rows = []
for src in ("m1", "m2"):
    for T in (MODELS if src == "m1" else M2_MODELS):
        Q = pd.concat([load(T, s, src) for s in SEEDS])
        F = Q[(Q.family == "forall") & (~Q.yes)]
        for mcol, lab in (("m_van", "바닐라"), ("m_b", "b")):
            if mcol not in F:
                continue
            for n in (2, 4, 6, 8):
                D = F[F.N == n]
                bc, bo = fit(D, mcol)
                bs = [fit(D.iloc[i], mcol) for i in boot_idx(D.cl.to_numpy(), rng)]
                lo_o, hi_o = ci([b[1] for b in bs])
                r = bo / bc if bc != 0 else np.nan
                lo_r, hi_r = ci([b[1] / b[0] if b[0] != 0 else np.nan for b in bs])
                rows.append(dict(E=src, 모델=MNAME[T], 방법=lab, N=n, b_cx=bc, b_O=bo, b_O_lo=lo_o, b_O_hi=hi_o,
                                 ratio=r, ratio_lo=lo_r, ratio_hi=hi_r, 이론=n - 1))
        print(src, T, file=sys.stderr)
R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/t7.csv", index=False)
R["b_O [CI]"] = [f"{r.b_O:+.3f} [{r.b_O_lo:+.3f}, {r.b_O_hi:+.3f}]" for r in R.itertuples()]
R["비율 [CI]"] = [f"{r.ratio:.2f} [{r.ratio_lo:.2f}, {r.ratio_hi:.2f}]" for r in R.itertuples()]
pd.set_option("display.width", 250)
say("T7 보상: ∀ 정답 No, m ~ 절편(seed) + b_cx·E(반례) + b_O·mean(E 나머지). 쌍 재추출 1,000회. 이론값(같은 가중치 평균) = N−1, min = 0")
for src in ("m1", "m2"):
    d = R[R.E == src]
    say(f"-- E = {src}")
    say(d[["모델", "방법", "N", "b_cx", "b_O [CI]", "비율 [CI]", "이론"]].round(3).to_string(index=False))
open(f"{OUT}/t7_report.txt", "w").write("\n".join(L))
