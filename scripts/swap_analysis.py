"""docs/swap_check.md 3절 분석 (실행 전 작성 2026-12-03). 레포 루트에서: python <이 파일> [결과 폴더=results/swap/raw]"""
import json
import os
import sys

import numpy as np
import pandas as pd

RAW = sys.argv[1] if len(sys.argv) > 1 else "results/swap/raw"
OUT = os.environ.get("OUT", "results/swap/analysis")
os.makedirs(OUT, exist_ok=True)
NB = 1000
rng = np.random.default_rng(0)
M1 = "results/coco2017_custom/raw/m1/coco2017_s1_m1_single_test_{T}.csv"
RUNS = {  # 이름 -> (파일, m1 을 읽을 모델, 기존 test 결과)
    "바닐라 7B": ("swap_s1_e1_qwen7b.csv", "qwen7b", "results/coco2017_custom/raw/vanilla/coco2017_s1_e1_test_qwen7b.csv"),
    "바닐라 InternVL3": ("swap_s1_e1_internvl8b.csv", "internvl8b", "results/coco2017_custom/raw/vanilla/coco2017_s1_e1_test_internvl8b.csv"),
    "바닐라 LLaVA": ("swap_s1_e1_llavaov7b.csv", "llavaov7b", "results/coco2017_custom/raw/vanilla/coco2017_s1_e1_test_llavaov7b.csv"),
    "바닐라 Qwen3-VL": ("swap_s1_e1_qwen3vl8b.csv", "qwen3vl8b", "results/coco2017_custom/raw/vanilla/coco2017_s1_e1_test_qwen3vl8b.csv"),
    "7B b": ("swap_s1_B_qwen7b_both.csv", "qwen7b", "results/coco2017_custom/raw/b/coco2017_s1_B_e1_test_qwen7b_both.csv"),
    "7B M1-Min 학생": ("swap_s1_B_qwen7b_both_m1min.csv", "qwen7b", "results/coco2017_custom/raw/b/coco2017_s1_B_e1_test_qwen7b_both_m1min.csv"),
    "7B M1-Mean 학생": ("swap_s1_B_qwen7b_both_m1mean.csv", "qwen7b", "results/coco2017_custom/raw/b/coco2017_s1_B_e1_test_qwen7b_both_m1mean.csv"),
}
REF_BN = {"바닐라 7B": {2: .45, 4: .18, 8: .11}, "바닐라 InternVL3": {2: .49, 4: .19, 8: .11}, "바닐라 LLaVA": {2: .49, 4: .12, 8: .08}}
VAN3 = ["바닐라 7B", "바닐라 InternVL3", "바닐라 LLaVA"]
L = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    L.append(s)


Q = pd.DataFrame([json.loads(l) for l in open("data/swap/swap_s1.jsonl")]).set_index("qid")


def slope(x, y):
    if len(x) < 3 or np.std(x) == 0:
        return np.nan
    return np.polyfit(x, y, 1)[0]


def boot_groups(g):
    codes, u = pd.factorize(pd.Series(g))
    idx = [np.flatnonzero(codes == k) for k in range(len(u))]
    return [np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))]) for _ in range(NB)]


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


RES = {}
for name, (f, T, old) in RUNS.items():
    p = f"{RAW}/{f}"
    if not os.path.exists(p):
        say(f"[없음] {name}: {p}")
        continue
    m = pd.read_csv(p).drop_duplicates("qid").set_index("qid")["m"].astype(float)
    s1 = pd.read_csv(M1.format(T=T)).drop_duplicates(["cls", "image_id"]).set_index(["cls", "image_id"])["m"]
    D = Q.join(m.rename("m"), how="inner")
    # 재현: C0 와 기존 test 결과
    o = pd.read_csv(old).drop_duplicates("qid").set_index("qid")["m"]
    c0 = D[D.cond == "C0"]
    d = (c0.m - o.reindex(c0.base_qid).to_numpy()).abs()
    say(f"\n######## {name}  (문항 {len(D):,}) C0 재현: 점수 차이 평균 {d.mean():.4f} 최대 {d.max():.4f}, 판정 일치 "
        f"{((c0.m > 0).to_numpy() == (o.reindex(c0.base_qid).to_numpy() > 0)).mean() * 100:.1f}%")
    base_m = c0.set_index("base_qid").m
    X = D[D.cond != "C0"].copy()
    X["dm"] = X.m - base_m.reindex(X.base_qid).to_numpy()
    X["s_old"] = [s1[(c, o_)] for c, o_ in zip(X.cls, X.old_id)]
    X["s_new"] = [s1[(c, n_)] for c, n_ in zip(X.cls, X.new_id)]
    X["ds"] = X.s_new - X.s_old
    # 나머지 사진 점수의 최솟값 (바꾼 자리 제외)
    X["s_O"] = [min(s1[(c, i)] for k, i in enumerate(ids) if k != pos) for c, ids, pos in zip(X.cls, X.image_ids, X.swap_pos)]
    groups = {"k_있음": X.cond.isin(["C1", "C2"]), "k_반례": X.cond.isin(["C3", "C4"]),
              "k_Yes약(새 최솟값)": (X.cond == "C5") & (X.s_new < X.s_O), "k_Yes강": X.cond == "C6"}
    r = {}
    rows = []
    for gname, gm in groups.items():
        for n in (2, 4, 8):
            sel = X[gm & (X.N == n)]
            k = slope(sel.ds.to_numpy(), sel.dm.to_numpy())
            bs = [slope(sel.ds.to_numpy()[i], sel.dm.to_numpy()[i]) for i in boot_groups(sel.swap_group.to_numpy())] if len(sel) > 5 else []
            lo, hi = ci(bs)
            r[(gname, n)] = (k, lo, hi, len(sel))
            rows.append({"기울기": gname, "N": n, "문항": len(sel), "k [CI]": f"{k:+.3f} [{lo:+.3f}, {hi:+.3f}]"})
    say(pd.DataFrame(rows).pivot_table(index="기울기", columns="N", values="k [CI]", aggfunc="first").to_string())
    # 용량-반응 모양: 정답 No 기반 문항마다 반례 자리 점수 s (C0, C3, C4, C7w/m/s) 와 m
    dose = []
    c0no = c0[c0.answer == "No"]
    for bq, r0 in c0no.iterrows():
        cx = r0.absent_positions[0]
        sO = min(s1[(r0.cls, i)] for k, i in enumerate(r0.image_ids) if k != cx)
        dose.append(dict(item=r0.base_qid, N=r0.N, s=s1[(r0.cls, r0.image_ids[cx])], m=r0.m, sO=sO, grp=r0.swap_group))
    for _, rr in X[X.cond.isin(["C3", "C4", "C7w", "C7m", "C7s"])].iterrows():
        sO = rr.s_O
        dose.append(dict(item=rr.base_qid, N=rr.N, s=rr.s_new, m=rr.m, sO=sO, grp=rr.swap_group))
    Dz = pd.DataFrame(dose)
    Dz["lo"] = np.minimum(Dz.s, Dz.sO)
    Dz["hi"] = np.maximum(Dz.s - Dz.sO, 0)

    def hinge(d):
        dm = d.groupby("item")[["m", "lo", "hi"]].transform("mean")
        y, a, b = (d.m - dm.m).to_numpy(), (d.lo - dm.lo).to_numpy(), (d.hi - dm.hi).to_numpy()
        coef, *_ = np.linalg.lstsq(np.column_stack([a, b]), y, rcond=None)
        return coef[1] / coef[0] if coef[0] != 0 else np.nan, coef
    # N마다 따로 맞춘다 (평균 모형은 N마다 기울기가 달라, 합치면 위 구간이 큰 N에 몰려 비율이 작아진다: 모의 데이터로 확인)
    shp = {}
    for n in (2, 4, 8):
        Dn = Dz[Dz.N == n]
        rat, coef = hinge(Dn)
        items = Dn.item.unique()
        gi = Dn.groupby("item").indices
        bs = []
        for _ in range(NB // 4):
            pick = rng.choice(items, len(items))
            sub = pd.concat([Dn.iloc[gi[it]].assign(item=f"{it}#{j}") for j, it in enumerate(pick)])
            bs.append(hinge(sub)[0])
        lo, hi = ci(bs)
        shp[n] = (rat, lo, hi, coef, int((Dn.hi > 0).sum()))
        say(f"용량-반응 N={n}: k_아래 {coef[0]:+.3f}, k_위 {coef[1]:+.3f}, k_위/k_아래 {rat:.2f} [{lo:.2f}, {hi:.2f}] "
            f"(점 {len(Dn)}, 위 구간 점 {int((Dn.hi > 0).sum())}, 문항 {len(items)})")
    r["shape"] = (float(np.mean([shp[n][0] for n in (2, 4, 8)])), shp)
    RES[name] = r
    X.to_csv(f"{OUT}/swap_rows_{name.replace(' ', '_')}.csv", index=False)

# ------------------------------------------------------------------ 예측 판정
say("\n######## 사전 예측 판정 (docs/swap_check.md 4절)")
ok = lambda b: "맞음" if b else "틀림"  # noqa: E731
g = lambda nm, k, n: RES[nm][(k, n)]  # noqa: E731
if all(v in RES for v in VAN3):
    p50 = all(g(v, "k_있음", n)[1] > 0 for v in VAN3 for n in (2, 4, 8))
    say("P50 k_있음 > 0 (CI 하한, 바닐라 3개 × N 3):", ok(p50))
    p51 = all(0.5 * REF_BN[v][n] <= g(v, "k_있음", n)[0] <= 2 * REF_BN[v][n] for v in VAN3 for n in (2, 4, 8)) and \
        all(g(v, "k_있음", 2)[0] / g(v, "k_있음", 8)[0] >= 2 for v in VAN3)
    say("P51 k_있음이 b_N의 0.5–2배 안, k(2)/k(8) ≥ 2:", ok(p51), {v: [round(g(v, "k_있음", n)[0], 3) for n in (2, 4, 8)] for v in VAN3})
    p52 = all(g(v, "k_반례", n)[0] < g(v, "k_있음", n)[0] for v in VAN3 for n in (4, 8))
    say("P52 k_반례 < k_있음 (N=4·8):", ok(p52), {v: [round(g(v, "k_반례", n)[0], 3) for n in (2, 4, 8)] for v in VAN3})
    p53 = all(g(v, "k_Yes약(새 최솟값)", 8)[0] / g(v, "k_Yes약(새 최솟값)", 2)[0] < 0.5 for v in VAN3)
    say("P53 k_Yes약(8)/k_Yes약(2) < 0.5:", ok(p53), {v: round(g(v, "k_Yes약(새 최솟값)", 8)[0] / g(v, "k_Yes약(새 최솟값)", 2)[0], 2) for v in VAN3})
    p54 = all(RES[v]["shape"][0] > 0.5 for v in VAN3)
    say("P54 k_위/k_아래 > 0.5:", ok(p54), {v: round(RES[v]["shape"][0], 2) for v in VAN3})
    if all(v in RES for v in ("7B b", "7B M1-Min 학생", "7B M1-Mean 학생")):
        kv = g("바닐라 7B", "k_있음", 8)[0]
        p55 = all(g(s, "k_있음", 8)[0] < 0.5 * kv and RES[s]["shape"][0] < 0.5 for s in ("7B b", "7B M1-Min 학생")) and \
            all(g("7B M1-Mean 학생", "k_있음", n)[1] > 0 for n in (2, 4, 8)) and RES["7B M1-Mean 학생"]["shape"][0] > 0.5
        say("P55 대조 (b·M1-Min은 min, M1-Mean은 평균):", ok(p55),
            {s: (round(g(s, "k_있음", 8)[0], 3), round(RES[s]["shape"][0], 2)) for s in ("7B b", "7B M1-Min 학생", "7B M1-Mean 학생")})
    if "바닐라 Qwen3-VL" in RES:
        p56 = RES["바닐라 Qwen3-VL"]["shape"][0] < min(RES[v]["shape"][0] for v in VAN3)
        say("P56 Qwen3-VL 비율이 바닐라 3개보다 작다:", ok(p56), round(RES["바닐라 Qwen3-VL"]["shape"][0], 2))
open(f"{OUT}/report.txt", "w").write("\n".join(L))
pd.to_pickle(RES, f"{OUT}/res.pkl")
