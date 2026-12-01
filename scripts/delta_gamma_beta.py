"""학생·기준 방법의 N별 Δ, γ(부트스트랩 CI), β(넓힌 격자 + R² 곡선). docs/paper_story.md 4·5절.
레포 루트에서:  python scripts/delta_gamma_beta.py <out_dir> [tag=qwen7b] [seed=1]
  - Δ = 최소 쌍의 m(forall_yes) − m(forall_no). γ = log 평균Δ 대 log N 의 기울기(부호 반대), N별 재추출 2,000회.
    test_extN 결과가 있는 방법은 N=10·12·14 까지 포함한 γ 도 낸다.
  - β: agg_analysis.BETAS(원시 β 최대 10)를 100 까지 넓힌 격자. R² 가 최댓값과 .005 이내인 범위(flat_lo, flat_hi)를 함께 낸다.
    min 쪽에서는 R² 곡선이 평평해 β 가 정해지지 않으므로 학생끼리의 비교는 γ 로 한다.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.agg_analysis import BETAS, r2_with_N_intercept, softmin  # noqa: E402
from src.dab_eval import RAW, _read, load_methods, question_table  # noqa: E402

TAG, SEED = sys.argv[2] if len(sys.argv) > 2 else "qwen7b", int(sys.argv[3]) if len(sys.argv) > 3 else 1
out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
RNG = np.random.default_rng(0)
NB = 2000
NAMES = {"base": "바닐라", "DAB(a=0.1)": "DAB a0.1", "DAB(a=0.5)": "DAB a0.5", "M1mean": "m1 평균", "M2": "m2",
         "M1": "m1 상한", "B[both_m2mean]": "M2-Mean 학생", "B[both]": "b", "B[both_m1min]": "M1-Min 학생",
         "B[both_gt]": "GT 학생", "B[ce]": "CE SFT"}
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)


def methods(split):
    Q = question_table(SEED, split)
    M = dict(load_methods(TAG, SEED, split))
    f = f"{RAW}/m1/coco2017_s{SEED}_m1_agg_{split}_{TAG}.csv"
    if os.path.exists(f):   # m1 평균: ∀ 평균 / ∃ max
        A = pd.read_csv(f).drop_duplicates("qid").set_index("qid")
        fam = A.qtype.str.split("_").str[0]
        M["M1mean"] = A.m_mean.where(fam == "forall", A.m_max).astype(float)
    return Q, {k: M[k] for k in NAMES if k in M}


# ------------------------------------------------------------------ Δ, γ
def pair_delta(Q, m):
    d = Q[(Q.family == "forall") & Q.index.isin(m.index)].copy()
    d["m"] = m.loc[d.index].astype(float)
    P = d.pivot_table(index=["pair_id", "N"], columns="qtype", values="m").dropna().reset_index()
    P["delta"] = P.forall_yes - P.forall_no
    return P


def gamma(groups, Ns):
    y = np.log([max(groups[n].mean(), 1e-6) for n in Ns])
    return -np.polyfit(np.log(Ns), y, 1)[0]


def gamma_ci(groups, Ns):
    g = gamma(groups, Ns)
    bs = [gamma({n: RNG.choice(groups[n], len(groups[n])) for n in Ns}, Ns) for _ in range(NB)]
    return g, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


Qt, Mt = methods("test")
have_ext = os.path.exists(f"data/splits/coco2017_seed{SEED}/test_extN.jsonl")
Qe, Me = methods("test_extN") if have_ext else (None, {})
drows, grows = [], []
for k, m in Mt.items():
    P = pair_delta(Qt, m)
    groups = {int(n): P[P.N == n].delta.to_numpy() for n in sorted(P.N.unique())}
    if k in Me:
        Pe = pair_delta(Qe, Me[k])
        groups.update({int(n): Pe[Pe.N == n].delta.to_numpy() for n in sorted(Pe.N.unique())})
    for n, d in groups.items():
        bs = [RNG.choice(d, len(d)).mean() for _ in range(NB)]
        drows.append(dict(method=NAMES[k], N=n, n_pairs=len(d), delta=d.mean(), lo=np.percentile(bs, 2.5),
                          hi=np.percentile(bs, 97.5), neg_frac=float((d <= 0).mean())))
    Ns_in = [n for n in (2, 4, 6, 8) if n in groups]
    g, lo, hi = gamma_ci(groups, Ns_in)
    row = dict(method=NAMES[k], gamma_2_8=g, lo=lo, hi=hi, ratio_8_2=groups[8].mean() / groups[2].mean())
    if k in Me:
        Ns_all = sorted(groups)
        g2, lo2, hi2 = gamma_ci(groups, Ns_all)
        g3, lo3, hi3 = gamma_ci(groups, [n for n in Ns_all if n >= 8])
        row.update(gamma_2_14=g2, lo_2_14=lo2, hi_2_14=hi2, gamma_8_14=g3, lo_8_14=lo3, hi_8_14=hi3,
                   ratio_14_2=groups[14].mean() / groups[2].mean())
    grows.append(row)
D, G = pd.DataFrame(drows), pd.DataFrame(grows)
D.to_csv(f"{out_dir}/delta_{TAG}_s{SEED}.csv", index=False)
G.to_csv(f"{out_dir}/gamma_{TAG}_s{SEED}.csv", index=False)
print(f"[{TAG} seed {SEED}] N별 평균 Δ (짝 단위 m_yes − m_no)")
print(D.pivot(index="method", columns="N", values="delta").reindex([NAMES[k] for k in Mt]).round(2).to_string())
print("\nΔ ≤ 0 인 짝의 비율")
print(D.pivot(index="method", columns="N", values="neg_frac").reindex([NAMES[k] for k in Mt]).round(2).to_string())
print("\nγ")
print(G.round(3).to_string(index=False))

# ------------------------------------------------------------------ β (넓힌 격자)
single = _read(f"{RAW}/m1/coco2017_s{SEED}_m1_single_test_{TAG}.csv")
ev = single.drop_duplicates("key").set_index("key")["m"]
pos = np.logspace(-2, 2, 33)                       # 원래 격자(−2..1, 13점)를 포함. 원시 β 최대 10 -> 100
WIDE = np.concatenate([-pos[::-1], [0.0], pos])
NBB = 200


def curves(m, E, N, betas):
    """X[b, q] = softmin_b(E_q). 반환: R² 곡선, X"""
    X = np.empty((len(betas), len(m)))
    for n in np.unique(N):
        ix = np.where(N == n)[0]
        S = np.stack([E[i] for i in ix])
        for j, b in enumerate(betas):
            X[j, ix] = softmin(S, b)
    return np.array([r2_with_N_intercept(m, X[j], N)[0] for j in range(len(betas))]), X


brows, crow = [], []
for k, m in Mt.items():
    if k == "M1":      # 증거가 자기 자신이라 정의상 min/max
        continue
    for fam in ("forall", "exists"):
        d = Qt[(Qt.family == fam) & Qt.index.isin(m.index)]
        keys = [[f"{c.replace(' ', '_')}|{i}" for i in ids] for c, ids in zip(d.cls, d.image_ids)]
        ok = [all(kk in ev.index for kk in ks) for ks in keys]
        d = d[ok]
        E = [ev.loc[ks].to_numpy(float) for ks, o in zip(keys, ok) if o]
        y, N = m.loc[d.index].to_numpy(float), d.N.to_numpy()
        esd = float(np.concatenate(E).std())
        c, X = curves(y, E, N, WIDE)
        j = int(c.argmax())
        old = np.isin(np.round(WIDE, 4), BETAS)
        jo = int(np.flatnonzero(old)[c[old].argmax()])
        bb = []
        for _ in range(NBB):
            s = RNG.integers(0, len(y), len(y))
            cb = [r2_with_N_intercept(y[s], X[q][s], N[s])[0] for q in range(len(WIDE))]
            bb.append(WIDE[int(np.argmax(cb))])
        near = np.flatnonzero(c >= c.max() - 0.005)     # R² 가 최댓값과 .005 이내인 β 범위
        brows.append(dict(method=NAMES[k], family=fam, n=len(y), esd=esd, old_best=WIDE[jo] * esd,
                          best_raw=WIDE[j], best=WIDE[j] * esd, lo=np.percentile(bb, 2.5) * esd,
                          hi=np.percentile(bb, 97.5) * esd, r2_best=c[j], r2_mean=c[len(pos)],
                          r2_old_max=c[np.flatnonzero(np.isclose(WIDE, 10.0))[0]], r2_max_end=c[-1], r2_min_end=c[0],
                          flat_lo=WIDE[near.min()] * esd, flat_hi=WIDE[near.max()] * esd))
        crow += [dict(method=NAMES[k], family=fam, beta_raw=b, beta_norm=b * esd, r2=v) for b, v in zip(WIDE, c)]
B, C = pd.DataFrame(brows), pd.DataFrame(crow)
B.to_csv(f"{out_dir}/beta_wide_{TAG}_s{SEED}.csv", index=False)
C.to_csv(f"{out_dir}/beta_curve_{TAG}_s{SEED}.csv", index=False)
print(f"\nβ (넓힌 격자: 원시 β 최대 100, 정규화 최대 {100 * B.esd.iloc[0]:.1f})")
print(B.round(3).to_string(index=False))
print("\n∀ R² 곡선 (원시 β, 반 자릿수 간격)")
sel = C[(C.family == "forall") & (C.beta_raw >= 0)]
piv = sel.pivot(index="method", columns="beta_raw", values="r2").reindex([NAMES[k] for k in Mt if k != "M1"])
show = [b for b in piv.columns if b == 0 or min((np.log10(b) * 2) % 1, 1 - (np.log10(b) * 2) % 1) < 1e-6]
print(piv[show].round(3).to_string())
