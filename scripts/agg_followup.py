"""집계 규칙 회귀의 후속 점검 (docs/agg_robustness.md 8절, P261–P268). 레포 루트에서:
  python scripts/agg_followup.py mock <out_dir>                              # 가짜 점수로 로직만 확인
  python scripts/agg_followup.py gate <out_dir>                              # 재현 관문만 (이미 아는 값만 찍는다)
  AGG_FOLLOWUP_COMMITTED=1 python scripts/agg_followup.py run <out_dir>      # 새 값. 예측을 커밋한 뒤에만
scripts/agg_robustness.py 의 자료 읽기·겹·재추출을 그대로 부른다 (그 파일은 고치지 않는다).
<out_dir> 에는 7절의 출력 summary.csv 가 있어야 한다 (gate 가 같은 값이 다시 나오는지 본다).
출력: <out_dir>/followup_{report.txt, summary.csv, beta.csv, weights.csv}
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import nnls

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import agg_robustness as ar  # noqa: E402

NB = ar.NB
ALL7, SIX, STU_MODELS, STU = ar.ALL7, ar.SIX, ar.STU_MODELS, ar.STU
ci = ar.ci
RULES = ("절편", "평균", "min", "max", "순위", "자리", "순위+자리")
PAIRS = (("평균−min", "평균", "min"), ("max−평균", "max", "평균"), ("순위−평균", "순위", "평균"),
         ("자리−평균", "자리", "평균"), ("자리−순위", "자리", "순위"), ("(순위+자리)−순위", "순위+자리", "순위"))
NS = (2, 4, 6, 8)
# 관문의 기준값. γ: appendix_numbers.md D-1 (results_tables.md 32-1절). C: results_tables.md 41절 (6) 의 All
GATE_GAMMA = {"qwen3b": 1.27, "qwen7b": 0.97, "qwen3vl8b": 0.47, "internvl8b": 1.26, "llavaov7b": 1.33, "idefics3": 1.19, "gemma4": 0.78}
GATE_C = {"qwen3b": (7.49, 7.71, 7.57, 7.67), "qwen7b": (15.13, 15.62, 15.23, 15.49), "qwen3vl8b": (29.81, 29.97, 30.23, 30.06),
          "internvl8b": (18.09, 18.87, 18.38, 18.44), "llavaov7b": (8.76, 8.91, 8.81, 8.78), "idefics3": (10.22, 10.43, 10.28, 10.10),
          "gemma4": (34.27, 34.51, 33.81, 34.66)}
L = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    L.append(s)


def f3(pt, lo, hi, nd=3):
    return f"{pt:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


# ---------------------------------------------------------------- 자료 (재추출 표본은 7절과 같다)
def targets(mock):
    Wt = {}
    for tag, name in ALL7.items():
        Q = ar.load_test(tag, mock)
        for fam, fn in ar.FAM.items():
            D = ar.prep_test(Q, fam)
            E = Q[Q.family == fam].E.to_numpy()
            D["Ep"] = {N: np.stack(E[ii]) for N, ii in D["ii"].items()}          # 원래 자리 순서
            if fam not in Wt:
                Wt[fam] = ar.make_W(D, np.random.default_rng(0))
            subs = ["Vanilla"] + ([s for s in STU.values() if f"m_{s}" in Q.columns] if fam == "forall" else [])
            for sub in subs:
                yield "test", tag, name, sub, fn, D, Q.loc[D["index"], f"m_{sub}"].to_numpy(), Wt[fam]
    Wc = None
    for tag, name in ALL7.items():
        E, M, seq_cls = ar.load_comp(tag, mock)
        D = ar.prep_comp(E, seq_cls)
        D["Ep"] = {E.shape[2]: E.reshape(-1, E.shape[2])}
        if Wc is None:
            Wc = ar.make_W(D, np.random.default_rng(0))
        for q, fn in (("all", "All"), ("any", "Any")):
            yield "구성비", tag, name, "Vanilla", fn, D, M[q].ravel(), Wc


# ---------------------------------------------------------------- 맞춤
def design(rule, Es, Ep, tr):
    if rule == "자리":
        return Ep
    if rule == "순위+자리":                       # ΣE 가 겹치므로 자리 하나를 뺀다 (모수 2N − 1)
        return np.column_stack([Es, Ep[:, :-1]])
    return ar.feat(rule, Es, tr)


def fit(D, y):
    """규칙마다 held-out 예측과 표본 안 계수 (N 별, 분할 절편)"""
    n = len(y)
    ho = {r: np.full(n, np.nan) for r in RULES}
    coef = {}
    for N, ii in D["ii"].items():
        Es, Ep, G, yy, fo = D["Es"][N], D["Ep"][N], D["G"][N], y[ii], D["fold"][ii]
        assert np.allclose(np.sort(Ep, axis=1), Es)
        every = np.ones(len(ii), bool)
        for r in RULES:
            X = np.column_stack([G, design(r, Es, Ep, every)])
            c, *_ = np.linalg.lstsq(X, yy, rcond=None)
            coef[(r, N)] = c[G.shape[1]:]
            for f in range(5):
                te = fo == f
                if not te.any():
                    continue
                X2 = np.column_stack([G, design(r, Es, Ep, ~te)])
                c2, *_ = np.linalg.lstsq(X2[~te], yy[~te], rcond=None)
                ho[r][ii[te]] = X2[te] @ c2
    assert all(np.isfinite(v).all() for v in ho.values())
    return ho, coef


def incell(W, e2, a, b, idx):
    """칸 안 R²(a) − 칸 안 R²(b) = (SSE_b − SSE_a) / SSE_절편만. 점추정과 재추출 CI"""
    d, z = e2[b][idx] - e2[a][idx], e2["절편"][idx]
    lo, hi = ci((W[:, idx] @ d) / (W[:, idx] @ z))
    return float(d.sum() / z.sum()), lo, hi


def gram(Wn, X, yy, G):
    """분할 절편을 지운 가중 정규방정식. Wn: [b, n] -> A [b, k, k], c [b, k]"""
    WX = Wn[:, :, None] * X[None]
    A = np.einsum("bni,nj->bij", WX, X)
    c = np.einsum("bni,n->bi", WX, yy)
    sw = Wn @ G
    sx = np.einsum("bni,ng->bgi", WX, G)
    sy = (Wn * yy[None]) @ G
    A -= np.einsum("bgi,bgj,bg->bij", sx, sx, 1 / sw)
    c -= np.einsum("bgi,bg,bg->bi", sx, sy, 1 / sw)
    return A, c


def nnls_gram(A, c):
    """min_x x'Ax − 2c'x, x ≥ 0"""
    k = len(c)
    Lc = np.linalg.cholesky(A + 1e-10 * np.trace(A) / k * np.eye(k))
    return nnls(Lc.T, np.linalg.solve(Lc, c))[0]


def nnls_all(D, y, W):
    """부호 제약(가중치 ≥ 0)을 둔 순위 통계량 가중치. 점추정 {N: [N]}, 재추출 {N: [NB, N]}"""
    pt, bs = {}, {}
    for N, ii in D["ii"].items():
        X, G, yy = D["Es"][N], D["G"][N], y[ii]
        A, c = gram(np.ones((1, len(ii))), X, yy, G)
        pt[N] = nnls_gram(A[0], c[0])
        out = []
        for b0 in range(0, NB, 200):
            A, c = gram(W[b0:b0 + 200][:, ii].astype(float), X, yy, G)
            out += [nnls_gram(A[j], c[j]) for j in range(len(A))]
        bs[N] = np.array(out)
    return pt, bs


def wls(Wn, X, yy):
    """가중 최소제곱 계수 [b, k]"""
    WX = Wn[:, :, None] * X[None]
    A = np.einsum("bni,nj->bij", WX, X)
    c = np.einsum("bni,n->bi", WX, yy)
    return np.linalg.solve(A, c[..., None])[..., 0]


def gslope(v):
    """γ = −(log v 대 log N 의 최소제곱 기울기). v: [..., 4]. 0 이하가 있으면 nan"""
    v = np.asarray(v, float)
    lx = np.log(np.array(NS, float))
    lx = lx - lx.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        ly = np.log(np.where(v > 0, v, np.nan))
    return -(ly * lx).sum(-1) / (lx ** 2).sum()


def beta_decomp(D, y, W):
    """평균 규칙의 β_N 과 γ 의 분해 (test, All). 반환: 점추정 {이름: [4]}, 재추출 {이름: [NB, 4]}"""
    keys = ("beta", "C", "Delta", "R", "beta_w", "kappa")
    P, B = {k: [] for k in keys}, {k: [] for k in keys}
    for N in NS:
        ii = D["ii"][N]
        x, yy, G, yes, cl = D["Es"][N].mean(1), y[ii], D["G"][N], D["yes"][ii], D["cl"][ii]
        o = np.argsort(cl, kind="stable")
        assert len(ii) % 2 == 0 and (cl[o][0::2] == cl[o][1::2]).all() and (yes[o][0::2] != yes[o][1::2]).all(), "최소 쌍이 아니다"
        X1 = np.column_stack([G, x])
        X2 = np.column_stack([G, (~yes).astype(float), x])
        for Wn, out in ((np.ones((1, len(ii))), P), (W[:, ii].astype(float), B)):
            npair = Wn[:, yes].sum(1)
            assert np.allclose(npair, Wn[:, ~yes].sum(1))
            be, bw = wls(Wn, X1, yy)[:, -1], wls(Wn, X2, yy)[:, -1]
            De = (Wn[:, yes] @ yy[yes] - Wn[:, ~yes] @ yy[~yes]) / npair
            C = N * (Wn[:, yes] @ x[yes] - Wn[:, ~yes] @ x[~yes]) / npair
            for k, v in zip(keys, (be, C, De, be * C / N - De, bw, De / (bw * C / N))):
                out[k].append(v)
        # 항등식 Δ = β C / N − R 을 잔차로 직접 확인
        c1, *_ = np.linalg.lstsq(X1, yy, rcond=None)
        r = yy - X1 @ c1
        assert abs((r[~yes].mean() - r[yes].mean()) - P["R"][-1][0]) < 1e-9, "항등식이 닫히지 않는다"
    P = {k: np.array([v[0] for v in P[k]]) for k in keys}
    B = {k: np.stack(B[k], axis=1) for k in keys}
    return P, B


def gammas(V):
    g = dict(obs=gslope(V["Delta"]), beta=gslope(V["beta"]), C=gslope(V["C"]), beta_w=gslope(V["beta_w"]), kappa=gslope(V["kappa"]))
    g["rule"] = 1 + g["beta"] + g["C"]
    g["rest"] = g["obs"] - g["rule"]
    return g


def analyze(data, fn, D, y, W):
    ho, coef = fit(D, y)
    e2 = {r: (y - ho[r]) ** 2 for r in RULES}
    every = np.arange(len(y))
    o, wrows, boots = {}, [], {}
    Rb = {r: ar.r2_boot(W, y, e2[r]) for r in RULES}
    for r in RULES:
        o[f"ho_{r}"] = ar.r2(y, ho[r])
        o[f"칸 안 {r}"] = 1 - e2[r].sum() / e2["절편"].sum()
        for N, ii in D["ii"].items():
            o[f"칸 안 {r} N{N}"] = 1 - e2[r][ii].sum() / e2["절편"][ii].sum()
    for nm, a, b in PAIRS:
        lo, hi = ci(Rb[a] - Rb[b])
        o[f"d {nm}"], o[f"d {nm} lo"], o[f"d {nm} hi"] = o[f"ho_{a}"] - o[f"ho_{b}"], lo, hi
        o[f"칸 안 d {nm}"], o[f"칸 안 d {nm} lo"], o[f"칸 안 d {nm} hi"] = incell(W, e2, a, b, every)
        for N, ii in D["ii"].items():
            o[f"칸 안 d {nm} N{N}"], o[f"칸 안 d {nm} N{N} lo"], o[f"칸 안 d {nm} N{N} hi"] = incell(W, e2, a, b, ii)
    # 부호 제약 가중치와 지수
    pt, bs = nnls_all(D, y, W)
    wb = ar.w_boot(D, y, W)                                   # 제약 없는 순위 가중치의 재추출 (7절과 같다)
    vb = ar.w_boot({**D, "Es": D["Ep"]}, y, W)                # 자리 가중치의 재추출
    for N in pt:
        p3, b3 = ar.lam(pt[N]), ar.lam(bs[N])
        for nm, p, b in zip(("λ⁺_min", "λ⁺_max", "c⁺"), p3, b3):
            lo, hi = ci(b)
            o[f"{nm} N{N}"], o[f"{nm} N{N} lo"], o[f"{nm} N{N} hi"] = float(p), lo, hi
            boots[(nm, N)] = b
        o[f"모두 0 비율 N{N}"] = float(np.isnan(b3[0]).mean())
        w, v = coef[("순위", N)], coef[("자리", N)]
        lo, hi = ci(wb[N].sum(1))
        o[f"Σw N{N}"], o[f"Σw N{N} lo"], o[f"Σw N{N} hi"] = float(w.sum()), lo, hi
        for j in range(N):
            lo, hi = ci(bs[N][:, j])
            lo2, hi2 = ci(vb[N][:, j])
            wrows.append(dict(N=N, j=j + 1, w_rank=w[j], w_rank_nn=pt[N][j], w_rank_nn_lo=lo, w_rank_nn_hi=hi, w_pos=v[j], w_pos_lo=lo2, w_pos_hi=hi2))
    brows = []
    if data == "test" and fn == "All":
        P, B = beta_decomp(D, y, W)
        for i, N in enumerate(NS):
            row = dict(N=N)
            for k in P:
                lo, hi = ci(B[k][:, i])
                row[k], row[f"{k}_lo"], row[f"{k}_hi"] = float(P[k][i]), lo, hi
            brows.append(row)
        gp, gb = gammas(P), gammas(B)
        for k in gp:
            lo, hi = ci(gb[k])
            o[f"γ_{k}"], o[f"γ_{k} lo"], o[f"γ_{k} hi"] = float(gp[k]), lo, hi
        o["γ 를 못 낸 재추출 비율"] = float(np.isnan(gb["rest"]).mean())
        o["γ 곱셈 분해의 차"] = float(abs(gp["obs"] - (1 + gp["beta_w"] + gp["C"] + gp["kappa"])))
        for i, N in enumerate(NS):
            o[f"C N{N}"] = float(P["C"][i])
    return o, pd.DataFrame(wrows), pd.DataFrame(brows), boots


# ---------------------------------------------------------------- 가짜 자료 점검
def selftest():
    rng = np.random.default_rng(1)
    n, N = 600, 8
    Ep = rng.normal(0, 3, (n, N))
    Es = np.sort(Ep, axis=1)
    G = (rng.integers(0, 3, n)[:, None] == np.arange(3)[None, :]).astype(float)
    y_min = 0.7 * Es[:, 0] + G @ np.array([0.1, 0.4, -0.2]) + rng.normal(0, 0.5, n)
    A, c = gram(np.ones((1, n)), Es, y_min, G)
    w = nnls_gram(A[0], c[0])
    Xd = Es - G @ (G.T @ Es / G.sum(0)[:, None])
    yd = y_min - G @ (G.T @ y_min / G.sum(0))
    w2 = nnls(Xd, yd)[0]
    say(f"[selftest] 부호 제약 가중치: 정규방정식 경로와 직접 경로의 최대 차이 {abs(w - w2).max():.2e}, λ⁺_min {ar.lam(w)[0]:+.2f} (min 형 자료라 1 근처여야 한다)")
    assert abs(w - w2).max() < 1e-6
    v = np.linspace(0.02, 0.2, N)
    D = dict(ii={N: np.arange(n)}, Es={N: Es}, Ep={N: Ep}, G={N: G}, fold=np.arange(n) % 5)
    ho, coef = fit(D, Ep @ v + rng.normal(0, 0.5, n))
    yy = Ep @ v
    say("[selftest] 자리 가중 자료의 계수 (뒤로 갈수록 커야 한다): " + " ".join(f"{x:+.2f}" for x in coef[("자리", N)]))
    assert np.argmax(coef[("자리", N)]) >= N - 2 and yy.std() > 0


# ---------------------------------------------------------------- 실행
def main(mode, out):
    os.makedirs(out, exist_ok=True)
    mock = mode == "mock"
    if mode == "run" and os.environ.get("AGG_FOLLOWUP_COMMITTED") != "1":
        sys.exit("run 은 예측(docs/agg_robustness.md 8절)을 커밋·push 한 뒤에만 돌린다: AGG_FOLLOWUP_COMMITTED=1")
    if mock:
        selftest()
    old = None if mock else pd.read_csv(f"{out}/summary.csv")
    rows, wts, betas, boots = [], [], [], {}
    ok = True
    say("######## 재현 관문 (이미 아는 값만 찍는다)")
    for data, tag, name, sub, fn, D, y, W in targets(mock):
        o, w, b, bt = analyze(data, fn, D, y, W)
        rows.append(dict(data=data, tag=tag, model=name, subject=sub, q=fn, **o))
        wts.append(w.assign(data=data, model=name, subject=sub, q=fn))
        if len(b):
            betas.append(b.assign(model=name, subject=sub))
        boots[(data, tag, sub, fn)] = bt
        if mock:
            continue
        r = old[(old.data == data) & (old.tag == tag) & (old.subject == sub) & (old.q == fn)].iloc[0]
        dev = max(abs(o[f"ho_{k}"] - r[f"ho_{k}"]) for k in ("절편", "평균", "min", "max", "순위"))
        dev = max(dev, abs(o["d 평균−min lo"] - r["d 평균−min lo"]), abs(o["d 평균−min hi"] - r["d 평균−min hi"]), abs(o["칸 안 평균"] - r["칸 안 R² 평균"]))
        good = dev < 1e-9
        txt = ""
        if data == "test" and fn == "All" and sub == "Vanilla":
            dg = abs(o["γ_obs"] - GATE_GAMMA[tag])
            dc = max(abs(o[f"C N{N}"] - c) for N, c in zip(NS, GATE_C[tag]))
            good &= dg <= 0.0051 and dc <= 0.0051 and o["γ 곱셈 분해의 차"] < 1e-9
            txt = f" | γ {o['γ_obs']:.2f} (기준 {GATE_GAMMA[tag]:.2f}), C " + " / ".join(f"{o[f'C N{N}']:.2f}" for N in NS) + f" (기준과 최대 차이 {dc:.4f})"
        ok &= good
        say(f"{data:4s} {name:14s} {sub:11s} {fn}: 7절의 held-out R² 5개·CI 와 최대 차이 {dev:.1e}{txt} -> {'같음' if good else '다름'}")
    say(f"재현 관문: {'통과' if ok else '실패'}" + (" (mock 은 비교하지 않는다)" if mock else ""))
    if mode == "gate" or (not mock and not ok):
        open(f"{out}/followup_gate_report.txt", "w").write("\n".join(L) + "\n")
        if not ok:
            say("재현 관문 실패 -> 새 값을 내지 않는다")
        return
    T = pd.DataFrame(rows)
    T.to_csv(f"{out}/followup_summary.csv", index=False)
    pd.concat(wts).to_csv(f"{out}/followup_weights.csv", index=False)
    Bt = pd.concat(betas)
    Bt.to_csv(f"{out}/followup_beta.csv", index=False)
    Wt = pd.concat(wts)

    def get(data, tag, sub, q):
        return T[(T.data == data) & (T.tag == tag) & (T.subject == sub) & (T.q == q)].iloc[0]

    def g3(o, k, nd=3):
        return f3(o[k], o[f"{k} lo"], o[f"{k} hi"], nd)

    say("\n######## 1. test, Vanilla, All: 칸 안 R² (held-out, 분모 = 절편만 둔 모형의 오차)")
    for tag, name in ALL7.items():
        o = get("test", tag, "Vanilla", "All")
        say(f"{name:14s} 평균 {o['칸 안 평균']:.3f} | min {o['칸 안 min']:.3f} | max {o['칸 안 max']:.3f} | 순위 {o['칸 안 순위']:.3f} | 평균−min {g3(o, '칸 안 d 평균−min')}"
            f" | 순위−평균 {g3(o, '칸 안 d 순위−평균')}")
    say("N 별 칸 안 R²: 평균 / min, 그리고 평균−min [CI]")
    for tag, name in ALL7.items():
        o = get("test", tag, "Vanilla", "All")
        say(f"{name:14s} " + " | ".join(f"N={N} {o[f'칸 안 평균 N{N}']:.3f} / {o[f'칸 안 min N{N}']:.3f}, {g3(o, f'칸 안 d 평균−min N{N}')}" for N in NS))
    med = {N: float(np.median([get("test", t, "Vanilla", "All")[f"칸 안 d 평균−min N{N}"] for t in ALL7])) for N in NS}
    say("7개 모델의 중앙값 (N = 2 / 4 / 6 / 8): " + " / ".join(f"{med[N]:+.3f}" for N in NS))
    say("\n######## 2. test, Vanilla, Any: 칸 안 R² 평균 / max, 그리고 max−평균 [CI]")
    for tag, name in ALL7.items():
        o = get("test", tag, "Vanilla", "Any")
        say(f"{name:14s} 전체 {o['칸 안 평균']:.3f} / {o['칸 안 max']:.3f}, {g3(o, '칸 안 d max−평균')} | "
            + " | ".join(f"N={N} {g3(o, f'칸 안 d max−평균 N{N}')}" for N in NS))
    say("\n######## 3. 부호 제약을 둔 순위 가중치의 지수 (λ⁺_min: 0 = 같은 가중치, 1 = min)")
    for tag, name in ALL7.items():
        for sub in ["Vanilla"] + (list(STU.values()) if tag in STU_MODELS else []):
            o = get("test", tag, sub, "All")
            say(f"test   {name:14s} {sub:11s} All λ⁺_min N=2/4/6/8 " + " / ".join(g3(o, f"λ⁺_min N{N}", 2) for N in NS)
                + f" | N=8 λ⁺_max {g3(o, 'λ⁺_max N8', 2)}, c⁺ {o['c⁺ N8']:.2f}")
    for tag, name in ALL7.items():
        o = get("test", tag, "Vanilla", "Any")
        say(f"test   {name:14s} Vanilla     Any N=8 λ⁺_max {g3(o, 'λ⁺_max N8', 2)}, λ⁺_min {g3(o, 'λ⁺_min N8', 2)}")
    for tag, name in ALL7.items():
        for fn in ("All", "Any"):
            o = get("구성비", tag, "Vanilla", fn)
            say(f"구성비 {name:14s} {fn} λ⁺_min {g3(o, 'λ⁺_min N8', 2)} | λ⁺_max {g3(o, 'λ⁺_max N8', 2)} | c⁺ {g3(o, 'c⁺ N8', 2)}")
    say("\n######## 4. 제약 없는 순위 가중치의 합 Σw (모든 사진의 점수가 1 오를 때 Joint 점수가 오르는 양)")
    for tag, name in ALL7.items():
        o = get("test", tag, "Vanilla", "All")
        say(f"test   {name:14s} All N=2/4/6/8 " + " / ".join(g3(o, f"Σw N{N}") for N in NS))
    for tag, name in ALL7.items():
        say(f"구성비 {name:14s} All {g3(get('구성비', tag, 'Vanilla', 'All'), 'Σw N8')} | Any {g3(get('구성비', tag, 'Vanilla', 'Any'), 'Σw N8')}")
    say("\n######## 5. 평균 규칙의 β_N 과 γ 의 분해 (test, All. Δ_N = β_N C_N / N − R_N)")
    for tag, name in ALL7.items():
        for sub in ["Vanilla"] + (list(STU.values()) if tag in STU_MODELS else []):
            o = get("test", tag, sub, "All")
            x = Bt[(Bt.model == name) & (Bt.subject == sub)].sort_values("N")
            say(f"{name:14s} {sub:11s} β_N " + " / ".join(f"{r.beta:.3f} [{r.beta_lo:.3f}, {r.beta_hi:.3f}]" for r in x.itertuples())
                + " | Δ_N " + " / ".join(f"{r.Delta:.3f}" for r in x.itertuples()) + " | R_N " + " / ".join(f"{r.R:+.3f}" for r in x.itertuples())
                + " | β^w_N " + " / ".join(f"{r.beta_w:.3f}" for r in x.itertuples()) + " | κ_N " + " / ".join(f"{r.kappa:.2f}" for r in x.itertuples()))
            say(f"{'':26s} γ_obs {g3(o, 'γ_obs', 2)} = 1 + γ_β {g3(o, 'γ_beta', 2)} + γ_C {g3(o, 'γ_C', 2)} + 나머지 {g3(o, 'γ_rest', 2)}"
                f" | 평균 규칙 몫 {g3(o, 'γ_rule', 2)} | 곱셈 분해: γ_β^w {g3(o, 'γ_beta_w', 2)}, γ_κ {g3(o, 'γ_kappa', 2)} | γ 를 못 낸 재추출 {o['γ 를 못 낸 재추출 비율']:.4f}")
    say("\n######## 6. 자리별 가중 모형 (held-out R². 차이는 [CI])")
    for data, subs in (("test", ["Vanilla", "min-target", "mean-target"]), ("구성비", ["Vanilla"])):
        for tag, name in ALL7.items():
            for sub in subs:
                if len(T[(T.data == data) & (T.tag == tag) & (T.subject == sub) & (T.q == "All")]) == 0:
                    continue
                o = get(data, tag, sub, "All")
                say(f"{data:4s} {name:14s} {sub:11s} All 평균 {o['ho_평균']:.3f} | 순위 {o['ho_순위']:.3f} | 자리 {o['ho_자리']:.3f} | 순위+자리 {o['ho_순위+자리']:.3f}"
                    f" | 자리−평균 {g3(o, 'd 자리−평균')} | 자리−순위 {g3(o, 'd 자리−순위')} | (순위+자리)−순위 {g3(o, 'd (순위+자리)−순위')}"
                    f" | 칸 안: 자리−평균 {g3(o, '칸 안 d 자리−평균')}")
    for tag, name in ALL7.items():
        o = get("test", tag, "Vanilla", "Any")
        say(f"test {name:14s} Vanilla     Any max {o['ho_max']:.3f} | 순위 {o['ho_순위']:.3f} | 자리 {o['ho_자리']:.3f} | 순위+자리 {o['ho_순위+자리']:.3f} | (순위+자리)−순위 {g3(o, 'd (순위+자리)−순위')}")
    say("자리별 가중치 (test, Vanilla, All, N = 8. 왼쪽이 첫 자리)")
    for name in ALL7.values():
        x = Wt[(Wt.data == "test") & (Wt.model == name) & (Wt.subject == "Vanilla") & (Wt.q == "All") & (Wt.N == 8)].sort_values("j")
        say(f"  {name:14s} " + " ".join(f"{v:+.3f}" for v in x.w_pos))
    say("부호 제약을 둔 순위별 가중치 (N = 8. 왼쪽이 가장 낮은 점수)")
    for data, sub in (("test", "Vanilla"), ("구성비", "Vanilla"), ("test", "min-target")):
        say(f"[{data}, {sub}, All]")
        x = Wt[(Wt.data == data) & (Wt.subject == sub) & (Wt.q == "All") & (Wt.N == 8)]
        for name in x.model.unique():
            say(f"  {name:14s} " + " ".join(f"{v:.3f}" for v in x[x.model == name].sort_values("j").w_rank_nn))

    # ---- 판정
    def ja(tag):
        return get("test", tag, "Vanilla", "All")

    say("\n######## 예측 판정")
    four = ("qwen3b", "internvl8b", "llavaov7b", "idefics3")
    pos = {t for t in four if ja(t)["γ_beta lo"] > 0}
    say(f"P261 γ_β 의 CI 하한 > 0 인 모델이 네 모델 가운데 정확히 InternVL3 와 LLaVA-OV: {sorted(ALL7[t] for t in pos)} -> {'맞음' if pos == {'internvl8b', 'llavaov7b'} else '틀림'}")
    n = sum(ja(t)["γ_beta hi"] < 0 for t in ("qwen3vl8b", "gemma4"))
    say(f"P262 Qwen3-VL 과 Gemma 4 의 γ_β CI 상한 < 0: {n}/2 -> {'맞음' if n == 2 else '틀림'}")
    o = ja("qwen3b")
    say(f"P263 3B 의 나머지 ≥ +0.15 이고 CI 하한 > 0: {g3(o, 'γ_rest', 2)} -> {'맞음' if o['γ_rest'] >= 0.15 and o['γ_rest lo'] > 0 else '틀림'}")
    lc = {t: get("구성비", t, "Vanilla", "All") for t in ALL7}
    a = sum(ja(t)["λ⁺_min N8 hi"] < 0.5 for t in SIX)
    b = sum(lc[t]["λ⁺_min N8 hi"] < 0.5 for t in SIX)
    top = max(ALL7, key=lambda t: lc[t]["λ⁺_min N8"])
    c3 = lc["qwen3b"]["λ⁺_max N8 lo"] >= 0.5
    say(f"P264 (i) test N=8 λ⁺_min CI 상한 < 0.5: {a}/6, (ii) 구성비 λ⁺_min CI 상한 < 0.5: {b}/6 이고 최대 {ALL7[top]}, (iii) 구성비 3B 의 λ⁺_max CI 하한 ≥ 0.5: {g3(lc['qwen3b'], 'λ⁺_max N8', 2)}"
        f" -> {'맞음' if a == 6 and b == 6 and top == 'qwen3vl8b' and c3 else '틀림'}")
    n, txt = 0, []
    for t in STU_MODELS:
        d = boots[("test", t, "min-target", "All")][("λ⁺_min", 8)] - boots[("test", t, "Vanilla", "All")][("λ⁺_min", 8)]
        lo, hi = ci(d)
        n += lo > 0
        txt.append(f"{ALL7[t]} {f3(get('test', t, 'min-target', 'All')['λ⁺_min N8'] - ja(t)['λ⁺_min N8'], lo, hi, 2)}")
    s7 = get("test", "qwen7b", "min-target", "All")["λ⁺_min N8"]
    say(f"P265 N=8 λ⁺_min(min-target) − λ⁺_min(Vanilla) 의 CI 하한 > 0: {n}/3 ({'; '.join(txt)}), 7B 학생의 λ⁺_min {s7:+.2f} ≥ 0.5 -> {'맞음' if n == 3 and s7 >= 0.5 else '틀림'}")
    n = sum(ja(t)["d 자리−평균 lo"] > 0 for t in ALL7)
    say(f"P266 test All held-out R²(자리) − R²(평균) 의 CI 하한 > 0 (7개 중 5개 이상): {n}/7 -> {'맞음' if n >= 5 else '틀림'}")
    top = max(ALL7, key=lambda t: ja(t)["d 자리−평균"])
    o = ja("qwen7b")
    say(f"P267 자리−평균이 가장 큰 모델 {ALL7[top]} (기준 Qwen2.5-VL-7B), 7B 의 자리−순위 {g3(o, 'd 자리−순위')} 의 CI 하한 > 0 -> {'맞음' if top == 'qwen7b' and o['d 자리−순위 lo'] > 0 else '틀림'}")
    o = ja("qwen3vl8b")
    say(f"P268 Qwen3-VL 의 held-out R²(순위) − R²(자리) 의 CI 하한 > 0: 자리−순위 {g3(o, 'd 자리−순위')} -> {'맞음' if o['d 자리−순위 hi'] < 0 else '틀림'}")
    if mock:
        say("(mock: 가짜 점수라 판정은 로직 확인용이다)")
    open(f"{out}/followup_report.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
