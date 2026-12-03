"""docs/mean_check.md T1–T6: 출력이 사진별 증거의 평균에 반응하는가 (CPU, 기존 결과 파일). 레포 루트에서 실행."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.agg_analysis import softmin  # noqa: E402

OUT = os.environ.get("OUT", "results/coco2017_custom/analysis/mean_check")
os.makedirs(OUT, exist_ok=True)
R = "results/coco2017_custom/raw"
MODELS = ["qwen3b", "qwen7b", "qwen3vl8b", "internvl8b", "llavaov7b"]
MNAME = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B", "internvl8b": "InternVL3-8B",
         "llavaov7b": "LLaVA-OV-7B"}
M2_MODELS = ["qwen3b", "qwen7b", "internvl8b"]
SEEDS = (1, 2, 3)
NB = 1000
BETAS = np.concatenate([-np.logspace(-2, 1.5, 15)[::-1], [0.0], np.logspace(-2, 1.5, 15)])
STUD7 = {"M1-Mean 학생": "both_m1mean", "M2-Mean 학생": "both_m2mean", "M1-Min 학생": "both_m1min", "CE SFT": "ce",
         "GT 학생": "both_gt", "단일 SFT (노출 일치)": "single_exp"}
L = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    L.append(s)


def rd(p):
    return pd.read_csv(p).drop_duplicates("qid").set_index("qid")


def sig(x):
    return 1 / (1 + np.exp(-x))


def load(T, S, src):
    """문항 표: qid, pair_id, N, family, yes, E(list), 그리고 출력 m 들."""
    Q = pd.DataFrame([json.loads(l) for l in open(f"data/splits/coco2017_seed{S}/test.jsonl")]).set_index("qid")
    Q["family"] = Q.qtype.str.split("_").str[0]
    Q["yes"] = Q.answer == "Yes"
    if src == "m1":
        s = pd.read_csv(f"{R}/m1/coco2017_s{S}_m1_single_test_{T}.csv").drop_duplicates("key").set_index("key")["m"]
        def ev(r):
            out = []
            for i in r.image_ids:
                k1, k2 = f"{r.cls}|{i}", f"{r.cls.replace(' ', '_')}|{i}"
                out.append(s[k1] if k1 in s.index else s[k2])
            return out
        Q["E"] = [ev(r) for r in Q.itertuples()]
    else:
        A = rd(f"{R}/m2/coco2017_s{S}_m2_post_test_{T}.csv")
        Q["E"] = [json.loads(x) for x in A["m_list"].reindex(Q.index)]
    Q["m_van"] = rd(f"{R}/vanilla/coco2017_s{S}_e1_test_{T}.csv")["m"].reindex(Q.index).astype(float)
    p = f"{R}/b/coco2017_s{S}_B_e1_test_{T}_both.csv"
    if os.path.exists(p):
        Q["m_b"] = rd(p)["m"].reindex(Q.index).astype(float)
    if T == "qwen7b" and S == 1:
        for nm, L_ in STUD7.items():
            Q[f"m_{nm}"] = rd(f"{R}/b/coco2017_s1_B_e1_test_qwen7b_{L_}.csv")["m"].reindex(Q.index).astype(float)
    Q["seed"] = S
    Q["cl"] = [f"{S}|{p}" if isinstance(p, str) else f"{S}|{q}" for q, p in zip(Q.index, Q.pair_id)]
    assert all(len(e) == n for e, n in zip(Q.E, Q.N))
    return Q


def ols_r2(y, Xcols, groups=None):
    cols = list(Xcols)
    if groups is not None:
        g, u = pd.factorize(groups)
        cols = [(g == k).astype(float) for k in range(len(u))] + cols
    else:
        cols = [np.ones(len(y))] + cols
    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    return 1 - res.var() / y.var(), coef


def boot_idx(cl, rng):
    codes, u = pd.factorize(pd.Series(cl))
    idx = [np.flatnonzero(codes == k) for k in range(len(u))]
    for _ in range(NB):
        yield np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def f3(pt, lohi=None, pct=False):
    s = (lambda x: f"{x:+.3f}")
    return s(pt) + (f" [{s(lohi[0])}, {s(lohi[1])}]" if lohi is not None else "")


# ------------------------------------------------------------------ 자료
DATA = {}
for src in ("m1", "m2"):
    for T in (MODELS if src == "m1" else M2_MODELS):
        DATA[(src, T)] = pd.concat([load(T, S, src) for S in SEEDS])
        print(src, T, len(DATA[(src, T)]), file=sys.stderr)


def pairs(Q, mcol):
    F = Q[Q.family == "forall"]
    rows = []
    for pid, g in F.groupby("cl"):
        if len(g) != 2:
            continue
        y, n = g[g.yes].iloc[0], g[~g.yes].iloc[0]
        j = n.absent_positions[0]
        Ey, En = np.array(y.E, float), np.array(n.E, float)
        O = np.delete(Ey, j)
        rows.append(dict(cl=pid, N=int(y.N), seed=int(y.seed), delta=y[mcol] - n[mcol], d=Ey[j] - En[j],
                         xmin=Ey.min() - En.min(), minO=O.min(), meanO=O.mean()))
    return pd.DataFrame(rows)


def t1t2(P, rng):
    y = P.delta.to_numpy()
    xs = {"평균 d/N": (P.d / P.N).to_numpy(), "합 d": P.d.to_numpy(), "min 차이": P.xmin.to_numpy()}
    r2 = {k: ols_r2(y, [x])[0] for k, x in xs.items()}
    r2o = ols_r2(y, [xs["평균 d/N"], P.minO.to_numpy()])[0]
    Ns = np.array(sorted(P.N.unique()))

    def expo(D):
        b = [ols_r2(D.delta.to_numpy()[D.N == n], [D.d.to_numpy()[D.N == n]])[1][-1] for n in Ns]
        b = np.array(b)
        return np.polyfit(np.log(Ns), np.log(np.clip(b, 1e-6, None)), 1)[0], b
    e, bN = expo(P)
    B = {"d_mean_sum": [], "d_mean_min": [], "dmin_O": [], "expo": []}
    for i in boot_idx(P.cl.to_numpy(), rng):
        D = P.iloc[i]
        yy = D.delta.to_numpy()
        a = ols_r2(yy, [(D.d / D.N).to_numpy()])[0]
        B["d_mean_sum"].append(a - ols_r2(yy, [D.d.to_numpy()])[0])
        B["d_mean_min"].append(a - ols_r2(yy, [D.xmin.to_numpy()])[0])
        B["dmin_O"].append(ols_r2(yy, [(D.d / D.N).to_numpy(), D.minO.to_numpy()])[0] - a)
        B["expo"].append(expo(D)[0])
    return dict(r2=r2, d_mean_sum=(r2["평균 d/N"] - r2["합 d"], ci(B["d_mean_sum"])),
                d_mean_min=(r2["평균 d/N"] - r2["min 차이"], ci(B["d_mean_min"])),
                dmin_O=(r2o - r2["평균 d/N"], ci(B["dmin_O"])), expo=(e, ci(B["expo"])), bN=bN, n=len(P))


def feats(Q):
    E = Q.E.to_list()
    mean = np.array([np.mean(e) for e in E])
    mn = np.array([np.min(e) for e in E])
    mx = np.array([np.max(e) for e in E])
    pmean = np.array([np.mean(sig(np.array(e))) for e in E]).clip(1e-6, 1 - 1e-6)
    pm_logit = np.log(pmean / (1 - pmean))
    prod = np.array([np.sum(np.log(sig(np.array(e)).clip(1e-12))) for e in E])
    # 자리 구간: 상대 자리 r = i/(N-1)
    pos = np.zeros((len(E), 3))
    for q, e in enumerate(E):
        n = len(e)
        for i, v in enumerate(e):
            r = i / (n - 1) if n > 1 else 0.0
            k = 0 if r < 1 / 3 else (2 if r > 2 / 3 else 1)
            pos[q, k] += v / n
    return dict(mean=mean, min=mn, max=mx, pmean=pm_logit, prod=prod, pos=pos)


def t3(Q, mcol, fam, rng):
    D = Q[Q.family == fam]
    y = D[mcol].to_numpy(float)
    F = feats(D)
    g = (D.seed.astype(str) + "|" + D.N.astype(str)).to_numpy()
    other = "min" if fam == "forall" else "max"

    def calc(ii):
        yy, gg = y[ii], g[ii]
        a = ols_r2(yy, [F["mean"][ii]], gg)[0]
        b = ols_r2(yy, [F[other][ii]], gg)[0]
        ab = ols_r2(yy, [F["mean"][ii], F[other][ii]], gg)[0]
        return a, b, ab
    a, b, ab = calc(np.arange(len(y)))
    bs = [calc(i) for i in boot_idx(D.cl.to_numpy(), rng)]
    d_other = (ab - a, ci([x[2] - x[0] for x in bs]))
    d_mean = (ab - b, ci([x[2] - x[1] for x in bs]))
    return dict(r2_mean=a, r2_other=b, r2_both=ab, d_other_given_mean=d_other, d_mean_given_other=d_mean, other=other)


def t4(Q, mcol):
    D = Q[Q.family == "forall"]
    y = D[mcol].to_numpy(float)
    F = feats(D)
    g = (D.seed.astype(str) + "|" + D.N.astype(str)).to_numpy()
    out = {"logit 평균": ols_r2(y, [F["mean"]], g)[0], "확률 평균": ols_r2(y, [F["pmean"]], g)[0],
           "확률 곱": ols_r2(y, [F["prod"]], g)[0], "min": ols_r2(y, [F["min"]], g)[0]}
    Emax = max(len(e) for e in D.E)
    best = (-1, None)
    for b in BETAS:
        x = np.array([softmin(np.array(e)[None, :], b)[0] for e in D.E])
        r = ols_r2(y, [x], g)[0]
        if r > best[0]:
            best = (r, b)
    out["최적 softmin"] = best[0]
    out["최적 β (원시)"] = best[1]
    return out


def t5(Q, mcol, rng):
    D = Q[Q.family == "forall"]
    y = D[mcol].to_numpy(float)
    F = feats(D)
    g = (D.seed.astype(str) + "|" + D.N.astype(str)).to_numpy()

    def calc(ii):
        r_eq = ols_r2(y[ii], [F["mean"][ii]], g[ii])[0]
        r_w, coef = ols_r2(y[ii], [F["pos"][ii, 0], F["pos"][ii, 1], F["pos"][ii, 2]], g[ii])
        w = coef[-3:]
        return r_w - r_eq, w[2] / w[0] if w[0] != 0 else np.nan, w
    dr, ratio, w = calc(np.arange(len(y)))
    bs = [calc(i) for i in boot_idx(D.cl.to_numpy(), rng)]
    return dict(dR2=(dr, ci([b[0] for b in bs])), ratio=(ratio, ci([b[1] for b in bs])), w=w,
                w_ci=[ci([b[2][k] for b in bs]) for k in range(3)])


rng = np.random.default_rng(0)
RES = {}
# ------------------------------------------------------------------ T1·T2
say("######## T1·T2 최소 쌍 (∀, seed 1·2·3 합침, E = m1). R²: Δ ~ c + b·x. 괄호 = 쌍 재추출 95% CI")
rows = []
for T in MODELS:
    Q = DATA[("m1", T)]
    for mcol, lab in (("m_van", "바닐라"), ("m_b", "b")):
        if mcol not in Q:
            continue
        r = t1t2(pairs(Q, mcol), rng)
        RES[("T1", T, lab)] = r
        rows.append({"모델": MNAME[T], "방법": lab, "쌍": r["n"], "R² 평균 d/N": f"{r['r2']['평균 d/N']:.3f}",
                     "R² 합 d": f"{r['r2']['합 d']:.3f}", "R² min 차이": f"{r['r2']['min 차이']:.3f}",
                     "평균 − 합": f3(*r["d_mean_sum"]), "평균 − min": f3(*r["d_mean_min"]),
                     "min_O 추가 ΔR²": f3(*r["dmin_O"]), "N별 기울기 지수": f3(*r["expo"]),
                     "기울기 b_N (N=2/4/6/8)": " / ".join(f"{v:.2f}" for v in r["bN"])})
say(pd.DataFrame(rows).to_string(index=False))
# 7B seed 1 학생 (참고)
Q1 = DATA[("m1", "qwen7b")]
Q1 = Q1[Q1.seed == 1]
rows = []
for nm in ["바닐라", *STUD7]:
    col = "m_van" if nm == "바닐라" else f"m_{nm}"
    r = t1t2(pairs(Q1, col), rng)
    rows.append({"방법 (7B seed 1)": nm, "R² 평균 d/N": f"{r['r2']['평균 d/N']:.3f}", "R² 합 d": f"{r['r2']['합 d']:.3f}",
                 "R² min 차이": f"{r['r2']['min 차이']:.3f}", "min_O 추가 ΔR²": f3(*r["dmin_O"]), "지수": f3(*r["expo"])})
say("\n-- 7B seed 1 학생 (참고)")
say(pd.DataFrame(rows).to_string(index=False))

# ------------------------------------------------------------------ T3
say("\n######## T3 문항 단위: m ~ (seed×N) 절편 + mean(E) [+ min 또는 max]. ΔR²(다른 것 ∣ 평균), ΔR²(평균 ∣ 다른 것)")
for src in ("m1", "m2"):
    rows = []
    for T in (MODELS if src == "m1" else M2_MODELS):
        Q = DATA[(src, T)]
        for fam in ("forall", "exists"):
            for mcol, lab in (("m_van", "바닐라"), ("m_b", "b")):
                if mcol not in Q:
                    continue
                r = t3(Q, mcol, fam, rng)
                RES[("T3", src, T, fam, lab)] = r
                rows.append({"모델": MNAME[T], "형식": fam, "방법": lab, "R² 평균": f"{r['r2_mean']:.3f}",
                             f"R² {r['other']}": f"{r['r2_other']:.3f}", "R² 둘 다": f"{r['r2_both']:.3f}",
                             f"ΔR²({r['other']}∣평균)": f3(*r["d_other_given_mean"]),
                             f"ΔR²(평균∣{r['other']})": f3(*r["d_mean_given_other"])})
    say(f"-- E = {src}")
    say(pd.DataFrame(rows).to_string(index=False))

# ------------------------------------------------------------------ T4
say("\n######## T4 ∀ R² (seed×N 절편, 공통 기울기): 무엇의 평균인가")
for src in ("m1", "m2"):
    rows = []
    for T in (MODELS if src == "m1" else M2_MODELS):
        Q = DATA[(src, T)]
        for mcol, lab in (("m_van", "바닐라"), ("m_b", "b")):
            if mcol not in Q:
                continue
            r = t4(Q, mcol)
            RES[("T4", src, T, lab)] = r
            rows.append({"모델": MNAME[T], "방법": lab, **{k: (f"{v:.3f}" if "β" not in k else f"{v:+.2f}") for k, v in r.items()}})
    say(f"-- E = {src}")
    say(pd.DataFrame(rows).to_string(index=False))

# ------------------------------------------------------------------ T5
say("\n######## T5 자리 가중치 (∀, E = m1): 같은 가중치 대비 ΔR², 뒤/앞 가중치 비, 가중치 (앞 / 가운데 / 뒤)")
rows = []
for T in MODELS:
    Q = DATA[("m1", T)]
    for mcol, lab in (("m_van", "바닐라"), ("m_b", "b")):
        if mcol not in Q:
            continue
        r = t5(Q, mcol, rng)
        RES[("T5", T, lab)] = r
        rows.append({"모델": MNAME[T], "방법": lab, "ΔR²": f3(*r["dR2"]), "w_뒤 / w_앞": f"{r['ratio'][0]:.2f} [{r['ratio'][1][0]:.2f}, {r['ratio'][1][1]:.2f}]",
                     "w 앞 / 가운데 / 뒤": " / ".join(f"{w:.2f}" for w in r["w"])})
say(pd.DataFrame(rows).to_string(index=False))

# ------------------------------------------------------------------ T6
say("\n######## T6 평균 모형 R² (∀ 바닐라): E = m1 대 E = m2")
for T in M2_MODELS:
    a = RES[("T4", "m1", T, "바닐라")]["logit 평균"]
    b = RES[("T4", "m2", T, "바닐라")]["logit 평균"]
    say(f"  {MNAME[T]}: m1 {a:.3f}, m2 {b:.3f}, 차이 {b - a:+.3f}")

open(f"{OUT}/report.txt", "w").write("\n".join(L))
pd.to_pickle(RES, f"{OUT}/res.pkl")
print("SAVED", file=sys.stderr)
