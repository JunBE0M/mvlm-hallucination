"""집계 규칙 회귀의 강건성 점검 (docs/agg_robustness.md, P252–P260). 레포 루트에서:
  python scripts/agg_robustness.py mock <out_dir>                              # 가짜 점수로 판정 로직만 확인
  python scripts/agg_robustness.py gate <out_dir>                              # 재현 관문만 (이미 아는 값만 찍는다)
  AGG_ROBUSTNESS_COMMITTED=1 python scripts/agg_robustness.py run <out_dir>    # 새 값. 예측을 커밋한 뒤에만
기존 스크립트는 고치지 않는다. 구성비 자료는 scripts/composition_analysis.py 의 load, folds, fit 을 그대로 부른다.
입력: data/splits/coco2017_seed{S}/test.jsonl, results/coco2017_custom/raw/{m1,vanilla,b}/…, data/composition/…, results/evidence_cd/d_raw/…
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import composition_analysis as ca  # noqa: E402

R = "results/coco2017_custom/raw"
ALL7 = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B", "internvl8b": "InternVL3-8B",
        "llavaov7b": "LLaVA-OV-7B", "idefics3": "Idefics3-8B", "gemma4": "Gemma 4 12B"}
SIX = [t for t in ALL7 if t != "qwen3vl8b"]
STU_MODELS = ("qwen3b", "qwen7b", "internvl8b")
STU = {"both": "min-target", "both_m2mean": "mean-target"}
SEEDS = (1, 2, 3)
NB = int(os.environ.get("NB", 2000))
RULES = ("절편", "평균", "min", "max", "순위", "pw:평균", "pw:min", "pw:max", "평균+min", "평균+제곱")
FAM = {"forall": "All", "exists": "Any"}
L = []

# 재현 관문의 기준값. test: results_tables.md 35절 (2) 의 표본 안 R² (절편만, min, 평균, max)
GATE_TEST = {
    "qwen3b": {"All": (.207, .386, .590, .431), "Any": (.008, .044, .637, .914)},
    "qwen7b": {"All": (.042, .382, .579, .213), "Any": (.014, .028, .685, .916)},
    "qwen3vl8b": {"All": (.007, .614, .633, .137), "Any": (.002, .021, .586, .923)},
    "internvl8b": {"All": (.102, .492, .707, .272), "Any": (.004, .023, .623, .922)},
    "llavaov7b": {"All": (.087, .443, .648, .234), "Any": (.008, .028, .639, .910)},
    "idefics3": {"All": (.029, .244, .428, .189), "Any": (.033, .071, .644, .882)},
    "gemma4": {"All": (.084, .450, .574, .173), "Any": (.001, .032, .618, .915)},
}
# 구성비: composition_ext.md 9-2절의 held-out R² (평균, min, max)
GATE_COMP = {
    "qwen3b": {"All": (.654, .168, .754), "Any": (.525, .100, .875)},
    "qwen7b": {"All": (.796, .251, .349), "Any": (.546, .062, .839)},
    "qwen3vl8b": {"All": (.547, .585, .087), "Any": (.389, .042, .910)},
    "internvl8b": {"All": (.803, .236, .506), "Any": (.528, .072, .869)},
    "llavaov7b": {"All": (.838, .216, .598), "Any": (.651, .106, .815)},
    "idefics3": {"All": (.755, .188, .473), "Any": (.549, .070, .821)},
    "gemma4": {"All": (.834, .364, .330), "Any": (.344, .039, .924)},
}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    L.append(s)


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


# ---------------------------------------------------------------- 자료
_QCACHE = {}


def questions(S):
    if S not in _QCACHE:
        Q = pd.DataFrame([json.loads(l) for l in open(f"data/splits/coco2017_seed{S}/test.jsonl")]).set_index("qid")
        Q["family"] = Q.qtype.str.split("_").str[0]
        Q["yes"] = Q.answer == "Yes"
        Q["seed"] = S
        Q["cl"] = [f"{S}|{p}" if isinstance(p, str) else f"{S}|{q}" for q, p in zip(Q.index, Q.pair_id)]
        _QCACHE[S] = Q
    return _QCACHE[S]


def rd(p):
    return pd.read_csv(p).drop_duplicates("qid").set_index("qid")


def load_test(tag, mock):
    """문항 표 (분할 3개): family, yes, N, seed, cls, cl, E(list, 원래 자리 순서), 출력 m 들"""
    parts = []
    for S in SEEDS:
        Q = questions(S).copy()
        s = pd.read_csv(f"{R}/m1/coco2017_s{S}_m1_single_test_{tag}.csv").drop_duplicates("key").set_index("key")["m"]
        E = []
        for r in Q.itertuples():
            row = []
            for i in r.image_ids:
                k1, k2 = f"{r.cls}|{i}", f"{r.cls.replace(' ', '_')}|{i}"
                row.append(s[k1] if k1 in s.index else s[k2])
            E.append(np.array(row, float))
        Q["E"] = E
        assert all(len(e) == n for e, n in zip(Q.E, Q.N))
        if not mock:
            Q["m_Vanilla"] = rd(f"{R}/vanilla/coco2017_s{S}_e1_test_{tag}.csv")["m"].reindex(Q.index).astype(float)
            for lab, nm in STU.items():
                p = f"{R}/b/coco2017_s{S}_B_e1_test_{tag}_{lab}.csv"
                if tag in STU_MODELS and os.path.exists(p):
                    Q[f"m_{nm}"] = rd(p)["m"].reindex(Q.index).astype(float)
        parts.append(Q)
    Q = pd.concat(parts)
    if mock:
        rng = np.random.default_rng(sum(tag.encode()))
        agg = {"mean": np.array([e.mean() for e in Q.E]), "min": np.array([e.min() for e in Q.E]), "max": np.array([e.max() for e in Q.E])}
        fa = (Q.family == "forall").to_numpy()
        base = 0.3 * Q.seed.to_numpy() - 0.1 * Q.N.to_numpy()
        Q["m_Vanilla"] = np.where(fa, 0.7 * agg["mean"], 0.7 * agg["max"]) + base + rng.normal(0, 1.0, len(Q))
        if tag in STU_MODELS:
            Q["m_min-target"] = np.where(fa, 0.7 * agg["min"], 0.7 * agg["max"]) + base + rng.normal(0, 1.0, len(Q))
            Q["m_mean-target"] = np.where(fa, 0.7 * agg["mean"], 0.7 * agg["max"]) + base + rng.normal(0, 1.0, len(Q))
    return Q


def class_folds(classes):
    cs = sorted(set(classes))
    cf = {c: k % 5 for k, c in enumerate(np.random.default_rng(0).permutation(cs))}
    return np.array([cf[c] for c in classes])


def prep_test(Q, fam):
    """한 문형의 배열 묶음. Es[N] 은 그 N 의 문항(ii[N] 순서)의 정렬된 점수 행렬"""
    q = Q[Q.family == fam]
    D = dict(N=q.N.to_numpy(), seed=q.seed.to_numpy(), cls=q.cls.to_numpy(), yes=q.yes.to_numpy(),
             cl=pd.factorize(q.cl)[0], strat=pd.factorize(q.seed.astype(str) + "|" + q.N.astype(str))[0],
             last=np.array([e[-1] for e in q.E]), index=q.index)
    D["fold"] = class_folds(D["cls"])
    D["ii"] = {N: np.where(D["N"] == N)[0] for N in sorted(set(D["N"]))}
    D["Es"] = {N: np.sort(np.stack(q.E.to_numpy()[ii]), axis=1) for N, ii in D["ii"].items()}
    D["G"] = {N: (D["seed"][ii][:, None] == np.array(SEEDS)[None, :]).astype(float) for N, ii in D["ii"].items()}
    return D


def load_comp(tag, mock):
    parts = []
    for s in SEEDS:
        ca.S = s
        parts.append(ca.load(tag, mock))
    E = np.concatenate([p[0] for p in parts])
    M = {q: np.concatenate([p[2][q] for p in parts]) for q in parts[0][2]}
    seq_cls = [c for p in parts for c, _ in p[4]]
    return E, M, seq_cls


def prep_comp(E, seq_cls):
    n, K, N = E.shape
    fold_seq = ca.folds(seq_cls)["클래스 단위"]
    D = dict(N=np.full(n * K, N), seed=np.zeros(n * K, int), cl=np.repeat(np.arange(n), K), strat=np.zeros(n * K, int),
             fold=np.repeat(fold_seq, K), k=np.tile(np.arange(K), n))
    D["ii"] = {N: np.arange(n * K)}
    D["Es"] = {N: np.sort(E.reshape(n * K, N), axis=1)}
    D["G"] = {N: np.ones((n * K, 1))}
    return D


# ---------------------------------------------------------------- 맞춤
def feat(rule, Es, tr):
    mean, mn, mx = Es.mean(1), Es[:, 0], Es[:, -1]
    if rule == "절편":
        return np.zeros((len(Es), 0))
    if rule in ("평균", "min", "max"):
        return {"평균": mean, "min": mn, "max": mx}[rule][:, None]
    if rule.startswith("pw:"):
        x = {"평균": mean, "min": mn, "max": mx}[rule[3:]]
        return np.column_stack([x] + [np.maximum(x - k, 0) for k in np.quantile(x[tr], [.25, .5, .75])])
    if rule == "순위":
        return Es
    if rule == "평균+min":
        return np.column_stack([mean, mn])
    if rule == "평균+제곱":
        return np.column_stack([mean, mean ** 2])
    raise ValueError(rule)


def fit_all(D, y):
    """규칙마다 held-out 예측과 표본 안 예측, 순위 통계량 가중치 (N 별)"""
    n = len(y)
    ho = {r: np.full(n, np.nan) for r in RULES}
    ins = {r: np.full(n, np.nan) for r in RULES}
    w = {}
    for N, ii in D["ii"].items():
        Es, G, yy, fo = D["Es"][N], D["G"][N], y[ii], D["fold"][ii]
        every = np.ones(len(ii), bool)
        for r in RULES:
            X = np.column_stack([G, feat(r, Es, every)])
            coef, *_ = np.linalg.lstsq(X, yy, rcond=None)
            ins[r][ii] = X @ coef
            if r == "순위":
                w[N] = coef[G.shape[1]:]
            for f in range(5):
                te = fo == f
                if not te.any():
                    continue
                X = np.column_stack([G, feat(r, Es, ~te)])
                c, *_ = np.linalg.lstsq(X[~te], yy[~te], rcond=None)
                ho[r][ii[te]] = X[te] @ c
    assert all(np.isfinite(v).all() for v in ho.values())
    return ho, ins, w


def make_W(D, rng):
    """재추출 가중치 [NB, 문항]. 묶음(cl)을 층(strat) 안에서 복원 추출한 횟수"""
    n = len(D["cl"])
    W = np.zeros((NB, n), np.float32)
    for s in np.unique(D["strat"]):
        items = np.where(D["strat"] == s)[0]
        u, inv = np.unique(D["cl"][items], return_inverse=True)
        m = len(u)
        draws = rng.integers(0, m, (NB, m))
        cnt = np.zeros((NB, m), np.float32)
        np.add.at(cnt, (np.repeat(np.arange(NB), m), draws.ravel()), 1)
        W[:, items] = cnt[:, inv]
    return W


def r2_boot(W, y, e2):
    sw, sy, syy = W.sum(1), W @ y, W @ (y * y)
    return 1 - (W @ e2) / (syy - sy * sy / sw)


def lam(w):
    """가중치 벡터(마지막 축이 순위) -> λ_min, λ_max, 무게중심. 합이 0 이하면 nan"""
    w = np.asarray(w, float)
    N = w.shape[-1]
    tot = w.sum(-1)
    tot = np.where(tot > 0, tot, np.nan)
    s = w / tot[..., None]
    lmin = (s[..., 0] - 1 / N) / (1 - 1 / N)
    lmax = (s[..., -1] - 1 / N) / (1 - 1 / N)
    cen = (s * (np.arange(N) / (N - 1))).sum(-1)
    return lmin, lmax, cen


def w_boot(D, y, W):
    """재추출마다 순위 통계량 회귀를 다시 맞춘 가중치 {N: [NB, N]} (가중 최소제곱, 정규방정식)"""
    out = {}
    for N, ii in D["ii"].items():
        X = np.column_stack([D["G"][N], D["Es"][N]])
        yy, g = y[ii], D["G"][N].shape[1]
        res = []
        for b0 in range(0, NB, 200):
            Wn = W[b0:b0 + 200][:, ii].astype(float)
            WX = Wn[:, :, None] * X[None]
            A = np.einsum("bni,nj->bij", WX, X)
            c = np.einsum("bni,n->bi", WX, yy)
            res.append(np.linalg.solve(A, c[..., None])[..., 0][:, g:])
        out[N] = np.concatenate(res)
    return out


def spearman(D, y, W):
    """분할 × N 칸마다 ρ(m, 평균/min/max) 를 내고 평균. 반환: 점추정 {N 또는 '전체': {집계: ρ}}, 재추출 [NB] 같은 꼴"""
    n = len(y)
    X = np.full((n, 3), np.nan)
    for N, ii in D["ii"].items():
        Es = D["Es"][N]
        X[ii] = np.column_stack([Es.mean(1), Es[:, 0], Es[:, -1]])
    cells = np.unique(D["strat"])
    size = {int((D["strat"] == c).sum()) for c in cells}
    assert len(size) == 1
    order = np.argsort(D["strat"], kind="stable")
    cellN = np.array([D["N"][D["strat"] == c][0] for c in cells])

    def rho(idx):                        # idx: [칸, 칸 크기]
        ry = rankdata(y[idx], axis=1)
        ry = ry - ry.mean(1, keepdims=True)
        out = []
        for j in range(3):
            rx = rankdata(X[idx, j], axis=1)
            rx = rx - rx.mean(1, keepdims=True)
            out.append((rx * ry).sum(1) / np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1)))
        return np.array(out)             # [3, 칸]

    def summ(r):
        d = {"전체": r.mean(1)}
        for N in sorted(set(cellN)):
            d[int(N)] = r[:, cellN == N].mean(1)
        return d

    pt = summ(rho(order.reshape(len(cells), -1)))
    bs = []
    for b in range(NB):
        idx = np.repeat(order, W[b, order].astype(int))
        bs.append(summ(rho(idx.reshape(len(cells), -1))))
    keys = list(pt)
    return pt, {k: np.array([x[k] for x in bs]) for k in keys}          # bs[k]: [NB, 3]


# ---------------------------------------------------------------- 한 대상의 분석
def analyze(D, y, W, test, want_resid=False):
    ho, ins, w = fit_all(D, y)
    e2 = {r: (y - ho[r]) ** 2 for r in RULES}
    R2h = {r: r2(y, ho[r]) for r in RULES}
    R2i = {r: r2(y, ins[r]) for r in RULES}
    Rb = {r: r2_boot(W, y, e2[r]) for r in RULES}
    o = {}
    for r in RULES:
        o[f"ho_{r}"], o[f"in_{r}"] = R2h[r], R2i[r]
    o["칸 안 R² 평균"] = 1 - e2["평균"].sum() / e2["절편"].sum()
    o["칸 안 R² min"] = 1 - e2["min"].sum() / e2["절편"].sum()
    o["칸 안 R² max"] = 1 - e2["max"].sum() / e2["절편"].sum()
    o["칸 안 R² 순위"] = 1 - e2["순위"].sum() / e2["절편"].sum()
    for nm, a, b in (("평균−min", "평균", "min"), ("max−평균", "max", "평균"), ("pw 평균−min", "pw:평균", "pw:min"),
                     ("pw max−평균", "pw:max", "pw:평균"), ("순위−평균", "순위", "평균"), ("(평균+min)−평균", "평균+min", "평균")):
        lo, hi = ci(Rb[a] - Rb[b])
        o[f"d {nm}"], o[f"d {nm} lo"], o[f"d {nm} hi"] = R2h[a] - R2h[b], lo, hi
    o["2차항 증가 (표본 안)"] = R2i["평균+제곱"] - R2i["평균"]
    wb = w_boot(D, y, W)
    wrows, boots = [], {}
    for N in w:
        pt, bs = lam(w[N]), lam(wb[N])
        bad = float(np.isnan(bs[0]).mean())
        for nm, p, b in zip(("λ_min", "λ_max", "무게중심"), pt, bs):
            lo, hi = ci(b)
            o[f"{nm} N{N}"], o[f"{nm} N{N} lo"], o[f"{nm} N{N} hi"] = float(p), lo, hi
            boots[(nm, N)] = b
        o[f"합 ≤ 0 비율 N{N}"] = bad
        tot = w[N].sum()
        for r_ in range(N):
            lo, hi = ci(wb[N][:, r_])
            wrows.append(dict(N=N, rank=r_ + 1, w=w[N][r_], lo=lo, hi=hi, share=w[N][r_] / tot if tot > 0 else np.nan))
    if test:
        pt, bs = spearman(D, y, W)
        for k in pt:
            tag = "" if k == "전체" else f" N{k}"
            o[f"ρ 평균{tag}"], o[f"ρ min{tag}"], o[f"ρ max{tag}"] = (float(x) for x in pt[k])
            for nm, a, b in (("ρ 평균−min", 0, 1), ("ρ max−평균", 2, 0)):
                lo, hi = ci(bs[k][:, a] - bs[k][:, b])
                o[f"{nm}{tag}"], o[f"{nm}{tag} lo"], o[f"{nm}{tag} hi"] = float(pt[k][a] - pt[k][b]), lo, hi
    resid = None
    if want_resid:
        r = y - ho["평균"]
        rows = []
        for N, ii in D["ii"].items():
            no, ye = ii[~D["yes"][ii]], ii[D["yes"][ii]]
            d = r[no].mean() - r[ye].mean()
            bd = (W[:, no] @ r[no]) / W[:, no].sum(1) - (W[:, ye] @ r[ye]) / W[:, ye].sum(1)
            lo, hi = ci(bd)
            o[f"잔차 No−Yes N{N}"], o[f"잔차 No−Yes N{N} lo"], o[f"잔차 No−Yes N{N} hi"] = float(d), lo, hi
            x = D["last"][ii].copy()
            rr = r[ii].copy()
            for S in SEEDS:
                m_ = D["seed"][ii] == S
                x[m_] -= x[m_].mean()
                rr[m_] -= rr[m_].mean()
            o[f"잔차~마지막 자리 기울기 N{N}"] = float((x * rr).sum() / (x ** 2).sum())
            mean_e = D["Es"][N].mean(1)
            q = pd.qcut(mean_e, 10, labels=False, duplicates="drop")
            for b_ in sorted(set(q)):
                s_ = q == b_
                rows.append(dict(N=N, decile=int(b_) + 1, mean_E=float(mean_e[s_].mean()), mean_resid=float(r[ii][s_].mean()), n=int(s_.sum())))
        resid = pd.DataFrame(rows)
    return o, pd.DataFrame(wrows), boots, resid


# ---------------------------------------------------------------- 재현 관문
def gate(mock):
    ok = True
    say("######## 재현 관문 (이미 아는 값만 찍는다)")
    for tag, name in ALL7.items():
        Q = load_test(tag, mock)
        for fam, fn in FAM.items():
            q = Q[Q.family == fam]
            y = q["m_Vanilla"].to_numpy()
            g, u = pd.factorize(q.seed.astype(str) + "|" + q.N.astype(str))
            G = (g[:, None] == np.arange(len(u))[None, :]).astype(float)
            got = []
            for a in (None, np.min, np.mean, np.max):
                X = G if a is None else np.column_stack([G, np.array([a(e) for e in q.E])])
                coef, *_ = np.linalg.lstsq(X, y, rcond=None)
                res = y - X @ coef
                got.append(1 - res.var() / y.var())
            if mock:
                say(f"[mock] test {name:14s} {fn}: 절편만/min/평균/max " + " / ".join(f"{v:.3f}" for v in got))
                continue
            dev = max(abs(a - b) for a, b in zip(got, GATE_TEST[tag][fn]))
            ok &= dev <= 0.00051
            say(f"test   {name:14s} {fn}: " + " / ".join(f"{v:.3f}" for v in got) + f"  최대 차이 {dev:.4f} -> {'같음' if dev <= 0.00051 else '다름'}")
    for tag, name in ALL7.items():
        E, M, seq_cls = load_comp(tag, mock)
        fo = ca.folds(seq_cls)["클래스 단위"]
        F = ca.feats(E)
        for q, fn in (("all", "All"), ("any", "Any")):
            y, got = M[q], []
            for a in ("평균", "min", "max"):
                pred = np.zeros_like(y)
                for f in range(5):
                    tr, te = fo != f, fo == f
                    c = ca.fit(F[a][tr], y[tr])
                    pred[te] = c[0] + c[1] * F[a][te]
                got.append(ca.r2(y.ravel(), pred.ravel()))
            if mock:
                say(f"[mock] 구성비 {name:14s} {fn}: 평균/min/max " + " / ".join(f"{v:.3f}" for v in got))
                continue
            dev = max(abs(a - b) for a, b in zip(got, GATE_COMP[tag][fn]))
            ok &= dev <= 0.00051
            say(f"구성비 {name:14s} {fn}: " + " / ".join(f"{v:.3f}" for v in got) + f"  최대 차이 {dev:.4f} -> {'같음' if dev <= 0.00051 else '다름'}")
    say(f"재현 관문: {'통과' if ok else '실패'}" + (" (mock 은 비교하지 않는다)" if mock else ""))
    return ok


# ---------------------------------------------------------------- 실행
def f3(o, k):
    return f"{o[f'd {k}']:+.3f} [{o[f'd {k} lo']:+.3f}, {o[f'd {k} hi']:+.3f}]"


def main(mode, out):
    os.makedirs(out, exist_ok=True)
    mock = mode == "mock"
    if mode == "run" and os.environ.get("AGG_ROBUSTNESS_COMMITTED") != "1":
        sys.exit("run 은 예측(docs/agg_robustness.md)을 커밋·push 한 뒤에만 돌린다: AGG_ROBUSTNESS_COMMITTED=1")
    ok = gate(mock)
    if mode == "gate" or (not mock and not ok):
        open(f"{out}/gate_report.txt", "w").write("\n".join(L) + "\n")
        if not ok:
            say("재현 관문 실패 -> 새 값을 내지 않는다")
        return
    rows, wts, res, boots = [], [], [], {}
    Wt = {}
    for tag, name in ALL7.items():
        Q = load_test(tag, mock)
        for fam, fn in FAM.items():
            D = prep_test(Q, fam)
            if fam not in Wt:
                Wt[fam] = make_W(D, np.random.default_rng(0))       # 문항 구조가 모델마다 같아 같은 재추출 표본을 쓴다
            subs = ["Vanilla"] + ([s for s in STU.values() if f"m_{s}" in Q.columns] if fam == "forall" else [])
            for sub in subs:
                y = Q.loc[D["index"], f"m_{sub}"].to_numpy()
                o, w, b, r = analyze(D, y, Wt[fam], test=True, want_resid=(fam == "forall"))
                rows.append(dict(data="test", tag=tag, model=name, subject=sub, q=fn, **o))
                wts.append(w.assign(data="test", model=name, subject=sub, q=fn))
                boots[("test", tag, sub, fn)] = b
                if r is not None:
                    res.append(r.assign(model=name, subject=sub))
                say(f"test   {name:14s} {sub:11s} {fn} 끝")
    Wc = None
    for tag, name in ALL7.items():
        E, M, seq_cls = load_comp(tag, mock)
        D = prep_comp(E, seq_cls)
        if Wc is None:
            Wc = make_W(D, np.random.default_rng(0))
        for q, fn in (("all", "All"), ("any", "Any")):
            o, w, b, _ = analyze(D, M[q].ravel(), Wc, test=False)
            rows.append(dict(data="구성비", tag=tag, model=name, subject="Vanilla", q=fn, **o))
            wts.append(w.assign(data="구성비", model=name, subject="Vanilla", q=fn))
            boots[("구성비", tag, "Vanilla", fn)] = b
            say(f"구성비 {name:14s} {fn} 끝")
    T = pd.DataFrame(rows)
    T.to_csv(f"{out}/summary.csv", index=False)
    pd.concat(wts).to_csv(f"{out}/weights.csv", index=False)
    if res:
        pd.concat(res).to_csv(f"{out}/residual_deciles.csv", index=False)

    def get(data, tag, sub, q):
        return T[(T.data == data) & (T.tag == tag) & (T.subject == sub) & (T.q == q)].iloc[0]

    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    say("\n######## 1. test, Vanilla, All: held-out R² (N 별 기울기 + 분할 절편, 클래스 단위 5겹)")
    for tag, name in ALL7.items():
        o = get("test", tag, "Vanilla", "All")
        say(f"{name:14s} 절편만 {o['ho_절편']:.3f} | min {o['ho_min']:.3f} | 평균 {o['ho_평균']:.3f} | max {o['ho_max']:.3f} | 순위 통계량 {o['ho_순위']:.3f}"
            f" | 평균−min {f3(o, '평균−min')} | 순위−평균 {f3(o, '순위−평균')} | (평균+min)−평균 {f3(o, '(평균+min)−평균')}"
            f" | 칸 안 R² 평균 {o['칸 안 R² 평균']:.3f}, min {o['칸 안 R² min']:.3f}, 순위 {o['칸 안 R² 순위']:.3f}")
    say("\n######## 2. test, Vanilla, All: Spearman (분할 × N 12칸 평균)과 비선형 맞춤")
    for tag, name in ALL7.items():
        o = get("test", tag, "Vanilla", "All")
        say(f"{name:14s} ρ 평균 {o['ρ 평균']:.3f}, min {o['ρ min']:.3f} | Δρ {o['ρ 평균−min']:+.3f} [{o['ρ 평균−min lo']:+.3f}, {o['ρ 평균−min hi']:+.3f}]"
            f" | N별 Δρ " + " / ".join(f"{o[f'ρ 평균−min N{N}']:+.3f} [{o[f'ρ 평균−min N{N} lo']:+.3f}, {o[f'ρ 평균−min N{N} hi']:+.3f}]" for N in (2, 4, 6, 8))
            + f" | 구간별 선형 held-out 평균 {o['ho_pw:평균']:.3f}, min {o['ho_pw:min']:.3f}, 차이 {f3(o, 'pw 평균−min')} | 2차항 증가 {o['2차항 증가 (표본 안)']:+.3f}")
    say("\n######## 3. test, All: 순위 통계량 가중치의 요약 (λ_min: 0 = 같은 가중치, 1 = min)")
    for tag, name in ALL7.items():
        for sub in ["Vanilla"] + (list(STU.values()) if tag in STU_MODELS else []):
            o = get("test", tag, sub, "All")
            say(f"{name:14s} {sub:11s} λ_min N=2/4/6/8 " + " / ".join(f"{o[f'λ_min N{N}']:+.2f} [{o[f'λ_min N{N} lo']:+.2f}, {o[f'λ_min N{N} hi']:+.2f}]" for N in (2, 4, 6, 8))
                + f" | 무게중심 N=8 {o['무게중심 N8']:.2f} [{o['무게중심 N8 lo']:.2f}, {o['무게중심 N8 hi']:.2f}] | λ_max N=8 {o['λ_max N8']:+.2f}")
    say("\n######## 4. test, All: 평균 규칙의 held-out 잔차 (No − Yes. 0 보다 작으면 반례가 같은 가중치보다 크게 반영된다)")
    for tag, name in ALL7.items():
        o = get("test", tag, "Vanilla", "All")
        say(f"{name:14s} " + " / ".join(f"N={N} {o[f'잔차 No−Yes N{N}']:+.2f} [{o[f'잔차 No−Yes N{N} lo']:+.2f}, {o[f'잔차 No−Yes N{N} hi']:+.2f}]" for N in (2, 4, 6, 8))
            + " | 마지막 자리 기울기 " + " / ".join(f"{o[f'잔차~마지막 자리 기울기 N{N}']:+.3f}" for N in (2, 4, 6, 8)))
    say("\n######## 5. 양성 대조 ①: 학생 (test, All)")
    for tag in STU_MODELS:
        for sub in STU.values():
            o = get("test", tag, sub, "All")
            say(f"{ALL7[tag]:14s} {sub:11s} held-out R² 평균 {o['ho_평균']:.3f}, min {o['ho_min']:.3f}, 순위 {o['ho_순위']:.3f} | 평균−min {f3(o, '평균−min')}"
                f" | Δρ {o['ρ 평균−min']:+.3f} [{o['ρ 평균−min lo']:+.3f}, {o['ρ 평균−min hi']:+.3f}] | 구간별 선형 차이 {f3(o, 'pw 평균−min')}")
    say("\n######## 6. 양성 대조 ②: Vanilla 의 Any (test)")
    for tag, name in ALL7.items():
        o = get("test", tag, "Vanilla", "Any")
        say(f"{name:14s} held-out R² 평균 {o['ho_평균']:.3f}, max {o['ho_max']:.3f}, 순위 {o['ho_순위']:.3f} | max−평균 {f3(o, 'max−평균')}"
            f" | ρ max−평균 {o['ρ max−평균']:+.3f} [{o['ρ max−평균 lo']:+.3f}, {o['ρ max−평균 hi']:+.3f}]"
            f" | λ_max N=8 {o['λ_max N8']:+.2f} [{o['λ_max N8 lo']:+.2f}, {o['λ_max N8 hi']:+.2f}] | 구간별 선형 max−평균 {f3(o, 'pw max−평균')}")
    say("\n######## 7. 구성비 자료 (N = 8, 반례 0–8장, 시퀀스 300개)")
    for tag, name in ALL7.items():
        for fn in ("All", "Any"):
            o = get("구성비", tag, "Vanilla", fn)
            say(f"{name:14s} {fn} held-out R² 평균 {o['ho_평균']:.3f}, min {o['ho_min']:.3f}, max {o['ho_max']:.3f}, 순위 {o['ho_순위']:.3f} | 순위−평균 {f3(o, '순위−평균')}"
                f" | 구간별 선형 평균 {o['ho_pw:평균']:.3f}, min {o['ho_pw:min']:.3f}, max {o['ho_pw:max']:.3f}"
                f" | λ_min {o['λ_min N8']:+.2f} [{o['λ_min N8 lo']:+.2f}, {o['λ_min N8 hi']:+.2f}] | λ_max {o['λ_max N8']:+.2f} [{o['λ_max N8 lo']:+.2f}, {o['λ_max N8 hi']:+.2f}]"
                f" | 무게중심 {o['무게중심 N8']:.2f} [{o['무게중심 N8 lo']:.2f}, {o['무게중심 N8 hi']:.2f}]")
    W8 = pd.concat(wts)
    say("\n######## 8. 순위별 가중치 (N = 8. 왼쪽이 가장 낮은 점수)")
    for data, sub, fn in (("test", "Vanilla", "All"), ("구성비", "Vanilla", "All"), ("test", "min-target", "All"), ("test", "Vanilla", "Any"), ("구성비", "Vanilla", "Any")):
        say(f"[{data}, {sub}, {fn}]")
        x = W8[(W8.data == data) & (W8.subject == sub) & (W8.q == fn) & (W8.N == 8)]
        for name in x.model.unique():
            say(f"  {name:14s} " + " ".join(f"{v:+.3f}" for v in x[x.model == name].sort_values("rank").w))

    # ---- 판정
    def ja(tag):
        return get("test", tag, "Vanilla", "All")

    say("\n######## 예측 판정")
    n = sum(ja(t)["d 평균−min lo"] > 0 for t in SIX)
    say(f"P252 test All held-out R²(평균) − R²(min) 의 CI 하한 > 0 (6개 모델 모두): {n}/6 -> {'맞음' if n == 6 else '틀림'}")
    n = sum(ja(t)["ρ 평균−min lo"] > 0 for t in SIX)
    say(f"P253 test All Δρ(평균 − min) 의 CI 하한 > 0 (6개 중 5개 이상): {n}/6 -> {'맞음' if n >= 5 else '틀림'}")
    n = sum(ja(t)["d pw 평균−min lo"] > 0 for t in SIX)
    say(f"P254 test All 구간별 선형 held-out R²(평균) − R²(min) 의 CI 하한 > 0 (6개 중 5개 이상): {n}/6 -> {'맞음' if n >= 5 else '틀림'}")
    n = sum(ja(t)["d 순위−평균"] <= 0.05 for t in SIX)
    say(f"P255 test All held-out R²(순위 통계량) − R²(평균) ≤ .05 (6개 중 5개 이상): {n}/6 -> {'맞음' if n >= 5 else '틀림'}")
    n = sum(ja(t)["λ_min N8 hi"] < 0.5 for t in SIX)
    say(f"P256 test All N=8 λ_min 의 CI 상한 < 0.5 (6개 중 5개 이상): {n}/6 -> {'맞음' if n >= 5 else '틀림'}")
    lc = {t: get("구성비", t, "Vanilla", "All") for t in ALL7}
    n = sum(lc[t]["λ_min N8 hi"] < 0.5 for t in SIX)
    top = max(ALL7, key=lambda t: lc[t]["λ_min N8"])
    say(f"P257 구성비 All λ_min 의 CI 상한 < 0.5 (6개 모델 모두): {n}/6, λ_min 이 가장 큰 모델 {ALL7[top]} (기준 Qwen3-VL-8B) -> "
        f"{'맞음' if n == 6 and top == 'qwen3vl8b' else '틀림'}")
    n = sum(get("test", t, "min-target", "All")["d 평균−min hi"] < 0 for t in ("qwen7b", "internvl8b"))
    say(f"P258 min-target 학생 (7B, InternVL3) held-out R²(min) − R²(평균) 의 CI 하한 > 0: {n}/2 -> {'맞음' if n == 2 else '틀림'}")
    n, txt = 0, []
    for t in STU_MODELS:
        d = boots[("test", t, "min-target", "All")][("λ_min", 8)] - boots[("test", t, "Vanilla", "All")][("λ_min", 8)]
        lo, hi = ci(d)
        pt = get("test", t, "min-target", "All")["λ_min N8"] - ja(t)["λ_min N8"]
        n += lo > 0
        txt.append(f"{ALL7[t]} {pt:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    say(f"P259 N=8 λ_min(min-target) − λ_min(Vanilla) 의 CI 하한 > 0 (3개 모델 모두): {n}/3 -> {'맞음' if n == 3 else '틀림'} ({'; '.join(txt)})")
    n = sum((get("test", t, "Vanilla", "Any")["d max−평균 lo"] > 0) and (get("test", t, "Vanilla", "Any")["λ_max N8"] >= 0.5) for t in ALL7)
    say(f"P260 test Any held-out R²(max) − R²(평균) 의 CI 하한 > 0 이고 N=8 λ_max ≥ 0.5 (7개 모델 모두): {n}/7 -> {'맞음' if n == 7 else '틀림'}")
    if mock:
        say("(mock: 가짜 점수라 판정은 로직 확인용이다)")
    open(f"{out}/report.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
