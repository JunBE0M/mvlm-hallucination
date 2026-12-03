"""docs/attention_check.md 2절 분석 (실행 전 작성 2026-12-03). 레포 루트에서: python <이 파일> [결과 폴더=results/attn/raw]"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.bench_mih import auc  # noqa: E402

RAW = sys.argv[1] if len(sys.argv) > 1 else "results/attn/raw"
OUT = os.environ.get("OUT", "results/attn/analysis")
os.makedirs(OUT, exist_ok=True)
CR = "results/coco2017_custom/raw"
MODELS = {"qwen7b": "Qwen2.5-VL-7B", "qwen3b": "Qwen2.5-VL-3B", "internvl8b": "InternVL3-8B"}
BEHAV = {"qwen7b": -1.012, "qwen3b": -1.180, "internvl8b": -1.116}   # mean_check.md T1 바닐라 지수
NB = 1000
rng = np.random.default_rng(0)
L = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    L.append(s)


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


def rd(p):
    return pd.read_csv(p).drop_duplicates("qid").set_index("qid")["m"].astype(float)


Q = pd.DataFrame([json.loads(l) for l in open("data/splits/coco2017_seed1/test.jsonl")]).set_index("qid")
F = Q[Q.qtype.str.startswith("forall")].copy()
RES = {}
for T, nm in MODELS.items():
    pa = f"{RAW}/attn_s1_test_{T}.csv"
    if not os.path.exists(pa):
        say(f"[없음] {nm}")
        continue
    A = pd.read_csv(pa).drop_duplicates("qid").set_index("qid")
    D = F.join(A[["m", "npz"]], how="inner")
    van = rd(f"{CR}/vanilla/coco2017_s1_e1_test_{T}.csv").reindex(D.index)
    say(f"\n######## {nm} (∀ {len(D)}문항). 측정 경로 m 과 기존 바닐라 m 차이: 평균 {(D.m - van).abs().mean():.4f}, 최대 {(D.m - van).abs().max():.4f}")
    a_img = {}
    for q, r in D.iterrows():
        z = np.load(r.npz)
        a_img[q] = z["img_sum"].mean(axis=(0, 1))             # [N] 층·헤드 평균 attention 몫
    D["a"] = [a_img[q] for q in D.index]
    D["share"] = [a / a.sum() for a in D.a]
    # A1 반례 사진 attention 몫의 N 지수
    No = D[D.answer == "No"].copy()
    No["a_cx"] = [a[p[0]] for a, p in zip(No.a, No.absent_positions)]
    Ns = np.array(sorted(No.N.unique()))

    def expo(d):
        return np.polyfit(np.log(Ns), np.log([d[d.N == n].a_cx.mean() for n in Ns]), 1)[0]
    e = expo(No)
    bs = [expo(pd.concat([No[No.N == n].sample(frac=1, replace=True, random_state=int(rng.integers(1e9))) for n in Ns])) for _ in range(NB)]
    lo, hi = ci(bs)
    say(f"A1 반례 사진 attention 몫: N별 평균 {[round(No[No.N == n].a_cx.mean(), 4) for n in Ns]}, 지수 {e:+.3f} [{lo:+.3f}, {hi:+.3f}] "
        f"(행동 지수 {BEHAV[T]:+.3f})")
    # A2 자리 구간별 몫 (몫 × N, 1 = 고르게)
    rows = []
    for _, r in D.iterrows():
        n = r.N
        for i, s in enumerate(r.share):
            rr = i / (n - 1)
            rows.append(dict(N=n, k=0 if rr < 1 / 3 else (2 if rr > 2 / 3 else 1), v=s * n))
    P = pd.DataFrame(rows)
    pos = P.groupby("k").v.mean()
    say(f"A2 자리 구간별 attention 몫 × N (앞 / 가운데 / 뒤): {pos.get(0, np.nan):.3f} / {pos.get(1, np.nan):.3f} / {pos.get(2, np.nan):.3f}")
    # A3 attention 가중 평균 vs 같은 가중치 평균 (E = m1)
    s1 = pd.read_csv(f"{CR}/m1/coco2017_s1_m1_single_test_{T}.csv").drop_duplicates(["cls", "image_id"]).set_index(["cls", "image_id"])["m"]
    E = [np.array([s1[(c, i)] for i in ids]) for c, ids in zip(D.cls, D.image_ids)]
    xe = np.array([e_.mean() for e_ in E])
    xa = np.array([(e_ * w).sum() for e_, w in zip(E, D.share)])
    y = van.to_numpy()
    g = D.N.astype(str).to_numpy()

    def r2(x, ii):
        gg, u = pd.factorize(pd.Series(g[ii]))
        X = np.column_stack([(gg == k).astype(float) for k in range(len(u))] + [x[ii]])
        coef, *_ = np.linalg.lstsq(X, y[ii], rcond=None)
        res = y[ii] - X @ coef
        return 1 - res.var() / y[ii].var()
    allx = np.arange(len(y))
    codes, u = pd.factorize(D.pair_id)
    idx = [np.flatnonzero(codes == k) for k in range(len(u))]
    rs = [np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))]) for _ in range(NB)]
    dr = r2(xa, allx) - r2(xe, allx)
    lo3, hi3 = ci([r2(xa, i) - r2(xe, i) for i in rs])
    say(f"A3 R²: 같은 가중치 평균 {r2(xe, allx):.3f}, attention 가중 평균 {r2(xa, allx):.3f}, 차이 {dr:+.3f} [{lo3:+.3f}, {hi3:+.3f}]")
    # B1·B2 개입
    dn, dy = f"{RAW}/interv_no_s1_{T}", f"{RAW}/interv_yes_s1_{T}"
    if not (os.path.isdir(dn) and os.path.isdir(dy)):
        say("개입 결과 없음")
        RES[T] = dict(expo=(e, lo, hi), pos=pos, dr=(dr, lo3, hi3))
        continue
    mno = {a: rd(f"{dn}/{'none' if a == 1 else 'absent'}_a{a:g}_all_post_image.csv") for a in (1, 0, 2, 3, 4)}
    myes = {a: rd(f"{dy}/{'none' if a == 1 else 'present'}_a{a:g}_all_post_image.csv") for a in (1, 2, 3, 4)}
    pairs = F.reset_index().pivot_table(index=["pair_id", "N"], columns="qtype", values="qid", aggfunc="first").dropna().reset_index()
    pairs["y1"] = myes[1].reindex(pairs.forall_yes).to_numpy()
    for a in (1, 0, 2, 3, 4):
        pairs[f"n{a}"] = mno[a].reindex(pairs.forall_no).to_numpy()
    for a in (2, 3, 4):
        pairs[f"ya{a}"] = myes[a].reindex(pairs.forall_yes).to_numpy()
    say(f"개입 기준(none) m 과 기존 바닐라 차이: 정답 No 평균 {(pairs.n1 - van.reindex(pairs.forall_no).to_numpy()).__abs__().mean():.4f}, "
        f"정답 Yes 평균 {(pairs.y1 - van.reindex(pairs.forall_yes).to_numpy()).__abs__().mean():.4f}")

    def recov(P, n, a):
        d2 = (P[P.N == 2].y1 - P[P.N == 2].n1).mean()
        dn_ = P[P.N == n]
        return ((dn_.y1 - dn_[f"n{a}"]).mean() - (dn_.y1 - dn_.n1).mean()) / (d2 - (dn_.y1 - dn_.n1).mean())
    rec = {}
    for n, a in ((4, 2), (6, 3), (8, 4)):
        pt = recov(pairs, n, a)
        bsr = [recov(pd.concat([pairs[pairs.N == k].sample(frac=1, replace=True, random_state=int(rng.integers(1e9))) for k in (2, n)]), n, a)
               for _ in range(NB)]
        rec[n] = (pt, *ci(bsr))
    say("B1 회복 비율 (α = N/2): " + ", ".join(f"N={n} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for n, v in rec.items()))
    blk = {}
    for n in (2, 4, 6, 8):
        d = (pairs[pairs.N == n].n0 - pairs[pairs.N == n].n1).to_numpy()
        blk[n] = (d.mean(), *ci([rng.choice(d, len(d)).mean() for _ in range(NB)]))
    say("B1 차단(α=0) 효과 m(No,α0) − m(No,none): " + ", ".join(f"N={n} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" for n, v in blk.items()))
    # B2 AUC (N=8): 바닐라(none), 개입(α=4 양쪽), m2
    m2 = rd(f"{CR}/m2/coco2017_s1_m2_post_test_{T}.csv")
    P8 = pairs[pairs.N == 8]
    yy = np.r_[np.ones(len(P8)), np.zeros(len(P8))].astype(bool)
    auc_none = auc(np.r_[P8.y1, P8.n1], yy)
    auc_iv = auc(np.r_[P8.ya4, P8.n4], yy)
    auc_m2 = auc(np.r_[m2.reindex(P8.forall_yes), m2.reindex(P8.forall_no)], yy)
    say(f"B2 ∀ AUC N=8: 개입 없음 {auc_none:.3f}, 반례·객체 사진 α=4 {auc_iv:.3f}, m2(격리 + min) {auc_m2:.3f}")
    RES[T] = dict(expo=(e, lo, hi), pos=pos, dr=(dr, lo3, hi3), rec=rec, blk=blk, auc=(auc_none, auc_iv, auc_m2))

say("\n######## 사전 예측 판정 (docs/attention_check.md 3절)")
ok = lambda b: "맞음" if b else "틀림"  # noqa: E731
got = [T for T in MODELS if T in RES]
if got:
    say("P62 지수 CI 상한 < 0 이고 |지수| < |행동 지수|:", ok(all(RES[T]["expo"][2] < 0 and abs(RES[T]["expo"][0]) < abs(BEHAV[T]) for T in got)),
        {MODELS[T]: round(RES[T]["expo"][0], 3) for T in got})
    say("P63 뒤 구간 몫 > 앞 구간:", ok(all(RES[T]["pos"].get(2, 0) > RES[T]["pos"].get(0, 0) for T in got)))
    c64 = sum(RES[T]["dr"][0] > 0 for T in got)
    say(f"P64 attention 가중 평균 R² > 같은 가중치: {c64}/{len(got)} ->", ok(c64 >= 2))
    gi = [T for T in got if "rec" in RES[T]]
    if gi:
        say("P65 N=8 회복 비율 CI가 (0, 1) 안:", ok(all(RES[T]["rec"][8][1] > 0 and RES[T]["rec"][8][2] < 1 for T in gi)),
            {MODELS[T]: tuple(round(v, 2) for v in RES[T]["rec"][8]) for T in gi})
        say("P66 차단 효과 CI 하한 > 0 (N=4·6·8):", ok(all(RES[T]["blk"][n][1] > 0 for T in gi for n in (4, 6, 8))))
        say("P67 바닐라 < 개입 < m2 (N=8 AUC):", ok(all(RES[T]["auc"][0] < RES[T]["auc"][1] < RES[T]["auc"][2] for T in gi)),
            {MODELS[T]: tuple(round(v, 3) for v in RES[T]["auc"]) for T in gi})
open(f"{OUT}/report.txt", "w").write("\n".join(L))
pd.to_pickle(RES, f"{OUT}/res.pkl")
