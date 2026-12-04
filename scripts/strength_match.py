"""실험 C: 증거 강도 매칭 (docs/evidence_cd.md). 레포 루트에서:
  python scripts/strength_match.py support <out_dir>    # 공변량(단일 사진 점수)만 본다. 공동 판단 점수 파일은 열지 않는다
  python scripts/strength_match.py run <out_dir>        # 본 분석. 사전 예측과 기준을 고정·커밋한 뒤에만 돌린다

쌍의 종류 (극성 실험의 최소 쌍, data/polarity/polarity_s{S}_main.jsonl)
  A (없음 한 장이 결정): 모두 있음(allP) 대 한 장 없음(oneN). 질문 All, NotAll
  B (있음 한 장이 결정): 모두 없음(allN) 대 한 장 있음(oneP). 질문 Any, None
증거 강도 (단일 사진 존재 질문의 margin s 를 정답 방향으로 맞춤): 있음 사진 s, 없음 사진 −s
  e_dec  결정적 사진의 강도 (A: 없음 사진, B: 있음 사진)
  e_cnt  같은 자리의 상대 사진 강도 (A: 있음 사진, B: 없음 사진).  d = e_dec + e_cnt = 그 자리의 단일 사진 점수 차이
  sur_mean, sur_min  바뀌지 않는 N−1장의 강도 (A: 있음 사진들, B: 없음 사진들)
매칭: 층(모델, seed, 클래스, N) 안에서 A 쌍과 B 쌍을 1:1, 비복원. 거리는 표준화한 공변량 차이의 최댓값, 허용 거리 이하만.
  L1  e_dec
  L2  e_dec, e_cnt, sur_mean, sur_min
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

MODELS = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B",
          "internvl8b": "InternVL3-8B", "llavaov7b": "LLaVA-OV-7B"}
SEEDS = (1, 2, 3)
R = "results/coco2017_custom/raw"
COV = {"L1": ["e_dec"], "L2": ["e_dec", "e_cnt", "sur_mean", "sur_min"]}
CALIPER = 0.5          # 표준화 거리의 허용값 (본 분석 고정값. support 는 비교용으로 다른 값도 센다)
D_MIN = 1.0            # 정규화 민감도 w = Δ / d 를 계산하는 최소 분모 (logit)
MIN_PAIRS = 30         # 모델 × N 칸의 매칭 쌍이 이보다 적으면 그 칸은 판정에 쓰지 않는다
NB = int(os.environ.get("NB", 2000))
BIG = 1e6


def single_scores(tag, seed):
    s = pd.read_csv(f"{R}/m1/coco2017_s{seed}_m1_single_test_{tag}.csv")
    return s.drop_duplicates(["cls", "image_id"]).set_index(["cls", "image_id"])["m"].astype(float)


def pair_table(seed):
    """쌍마다 한 줄: kind(A/B), cls, N, pos, 결정적 사진, 상대 사진, 주변 사진 (사진 번호만. 점수는 없다)"""
    Q = pd.DataFrame([json.loads(l) for l in open(f"data/polarity/polarity_s{seed}_main.jsonl")])
    rows = []
    for (st, pp), g in Q.groupby(["set", "pol_pair"]):
        one, ext = ("oneN", "allP") if st == "SA" else ("oneP", "allN")
        a, b = g[g.comp == one].iloc[0], g[g.comp == ext].iloc[0]
        ia, ib = list(a.image_ids), list(b.image_ids)
        diff = [i for i in range(len(ia)) if ia[i] != ib[i]]
        if len(diff) != 1:
            raise ValueError(f"최소 쌍이 아님: {pp} {diff}")
        j = diff[0]
        rows.append(dict(seed=seed, kind="A" if st == "SA" else "B", pol_pair=pp, cls=a.cls, N=int(a.N), pos=j,
                         dec_id=ia[j], cnt_id=ib[j], sur_ids=[x for i, x in enumerate(ia) if i != j],
                         qid_one=a.base_qid, qid_ext=b.base_qid))
    return pd.DataFrame(rows)


def add_cov(P, s):
    """단일 사진 점수로 공변량을 붙인다. 점수가 없는 사진이 있으면 그 쌍은 ok=False"""
    out = []
    for r in P.itertuples():
        sgn = -1.0 if r.kind == "A" else 1.0           # 결정적 사진: A 는 없음(−s), B 는 있음(+s)
        keys = [(r.cls, r.dec_id), (r.cls, r.cnt_id)] + [(r.cls, i) for i in r.sur_ids]
        if not all(k in s.index for k in keys):
            out.append(dict(ok=False))
            continue
        sur = -sgn * np.array([s[(r.cls, i)] for i in r.sur_ids])   # 주변: A 는 있음(+s), B 는 없음(−s)
        out.append(dict(ok=True, e_dec=sgn * s[(r.cls, r.dec_id)], e_cnt=-sgn * s[(r.cls, r.cnt_id)],
                        sur_mean=sur.mean(), sur_min=sur.min()))
    C = pd.concat([P.reset_index(drop=True), pd.DataFrame(out)], axis=1)
    C["d"] = C.e_dec + C.e_cnt
    return C


def pos_bin(pos, N):
    return "앞" if pos == 0 else ("뒤" if pos == N - 1 else "가운데")


def match(C, covs, caliper, by=("seed", "cls", "N"), pos="none"):
    """층 안에서 1:1 비복원 매칭. 반환: (A 쌍 색인, B 쌍 색인) 목록. 표준화는 모델 안의 A·B 합친 표준편차"""
    C = C[C.ok].copy()
    sd = {c: C[c].std() for c in covs}
    keys = list(by)
    if pos == "bin":
        C["_pos"] = [pos_bin(p, n) for p, n in zip(C.pos, C.N)]
        keys.append("_pos")
    elif pos == "exact":
        C["_pos"] = C.pos
        keys.append("_pos")
    res = []
    for _, g in C.groupby(keys):
        A, B = g[g.kind == "A"], g[g.kind == "B"]
        if len(A) == 0 or len(B) == 0:
            continue
        dist = np.max([np.abs(A[c].to_numpy()[:, None] - B[c].to_numpy()[None, :]) / sd[c] for c in covs], axis=0)
        cost = np.where(dist <= caliper, dist, BIG)
        ra, rb = linear_sum_assignment(cost)
        res += [(A.index[i], B.index[j]) for i, j in zip(ra, rb) if cost[i, j] < BIG]
    return res


def smd(C, pairs, covs):
    if pairs is None:
        a, b = C[(C.kind == "A") & C.ok], C[(C.kind == "B") & C.ok]
    else:
        a, b = C.loc[[p[0] for p in pairs]], C.loc[[p[1] for p in pairs]]
    return {c: (a[c].mean() - b[c].mean()) / np.sqrt((a[c].var() + b[c].var()) / 2) for c in covs}


def load_cov():
    out = {}
    for tag in MODELS:
        out[tag] = pd.concat([add_cov(pair_table(S), single_scores(tag, S)) for S in SEEDS], ignore_index=True)
    return out


def support(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    L = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        L.append(s)

    CV = load_cov()
    allc = COV["L2"] + ["d"]
    say("######## 단일 사진 점수가 모두 있는 쌍 (seed 3개 합, A 1,200쌍 · B 1,200쌍)")
    for tag, C in CV.items():
        say(f"{MODELS[tag]:15s} A {int((C.ok & (C.kind == 'A')).sum())}  B {int((C.ok & (C.kind == 'B')).sum())}")
    say("\n######## 공변량 분포 (평균 [5%, 50%, 95%]) 와 매칭 전 표준화 평균 차이 SMD (A − B)")
    for tag, C in CV.items():
        s0 = smd(C, None, allc)
        for c in allc:
            q = {k: np.percentile(C[(C.kind == k) & C.ok][c], [5, 50, 95]) for k in "AB"}
            mu = {k: C[(C.kind == k) & C.ok][c].mean() for k in "AB"}
            say(f"{MODELS[tag]:15s} {c:8s} A {mu['A']:6.2f} [{q['A'][0]:6.2f}, {q['A'][1]:6.2f}, {q['A'][2]:6.2f}]  "
                f"B {mu['B']:6.2f} [{q['B'][0]:6.2f}, {q['B'][1]:6.2f}, {q['B'][2]:6.2f}]  SMD {s0[c]:+.2f}")
        ok = C[C.ok]
        say(f"{'':15s} 결정적 사진을 단일 판독이 반대로 읽은 쌍 (e_dec ≤ 0): A {(ok[ok.kind == 'A'].e_dec <= 0).mean():.1%}  "
            f"B {(ok[ok.kind == 'B'].e_dec <= 0).mean():.1%} | d < {D_MIN}: A {(ok[ok.kind == 'A'].d < D_MIN).mean():.1%}  "
            f"B {(ok[ok.kind == 'B'].d < D_MIN).mean():.1%}")
    say("\n######## 매칭되는 쌍의 수 (모델별, N = 2 / 4 / 6 / 8 / 합. 층마다 A·B 각 5쌍, 최대 300 / N, 합 1,200)")
    rows = []
    for lev in ("L1", "L2"):
        for by, bn in ((("seed", "cls", "N"), "seed·클래스·N"), (("cls", "N"), "클래스·N"), (("N",), "N")):
            for pos in ("none", "bin", "exact"):
                for cal in (0.25, 0.5, 1.0):
                    for tag, C in CV.items():
                        pr = match(C, COV[lev], cal, by, pos)
                        nN = pd.Series([C.N[a] for a, _ in pr]).value_counts() if pr else pd.Series(dtype=int)
                        s1 = smd(C, pr, allc) if len(pr) > 1 else {c: np.nan for c in allc}
                        rows.append(dict(level=lev, strata=bn, pos=pos, caliper=cal, model=MODELS[tag],
                                         **{f"N{n}": int(nN.get(n, 0)) for n in (2, 4, 6, 8)}, total=len(pr),
                                         max_abs_smd=np.nanmax(np.abs(list(s1.values())))))
    T = pd.DataFrame(rows)
    T.to_csv(f"{out_dir}/support_counts.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    for lev in ("L1", "L2"):
        for bn in ("seed·클래스·N", "클래스·N", "N"):
            say(f"\n-- {lev}, 층 = {bn}. 칸은 'N=2/4/6/8 합 (매칭 뒤 최대 |SMD|)'")
            sub = T[(T.level == lev) & (T.strata == bn)]
            sub = sub.assign(cell=[f"{r.N2}/{r.N4}/{r.N6}/{r.N8} {r.total} ({r.max_abs_smd:.2f})" for r in sub.itertuples()])
            say(sub.pivot_table(index=["pos", "caliper"], columns="model", values="cell", aggfunc="first")[list(MODELS.values())].to_string())
    open(f"{out_dir}/support_report.txt", "w").write("\n".join(L) + "\n")


QS = ("All", "NotAll", "Any", "None")
KIND = {"All": "A", "NotAll": "A", "Any": "B", "None": "B"}
NS = (2, 4, 6, 8)
# 이름: (공변량 수준, 층, 허용 거리, 자리 일치). L2 가 주 분석. L2-정방향은 L2 에서 결정적 사진을 단일 판독이 반대로 읽은 쌍을 뺀 것
SAMPLES = {"L1": ("L1", ("seed", "cls", "N"), 0.5, "none"),
           "L2": ("L2", ("N",), CALIPER, "none"),
           "L2-엄격": ("L2", ("N",), 0.25, "none"),
           "L2-층": ("L2", ("seed", "cls", "N"), 0.5, "none"),
           "L2-층위치": ("L2", ("seed", "cls", "N"), 0.5, "exact")}
TRACK = ["docs/evidence_cd.md", "scripts/strength_match.py", "scripts/make_composition.py", "scripts/composition_analysis.py",
         "data/composition/manifest_s1.json", "data/composition/composition_s1.jsonl", "data/composition/images_s1.txt"]
FROZEN = (("## 3. 실험 C의 지표와 판정", "## 5. 실험 D의 문항"), ("## 6. 실험 D의 지표", "## 9. 비용"))


def verify_commit():
    """사전 예측 커밋 확인: 파일이 추적되고 커밋 뒤 바뀌지 않았는지, 예측 커밋이 원격에 있는지, 예측 절이 처음 커밋과 같은지"""
    import subprocess as sp

    def g(*a):
        return sp.run(["git", *a], capture_output=True, text=True)

    for f in TRACK:
        if g("ls-files", "--error-unmatch", f).returncode:
            raise SystemExit(f"git 이 추적하지 않음: {f}")
    if g("diff", "--quiet", "HEAD", "--", *TRACK).returncode:
        raise SystemExit("커밋 뒤에 바뀐 파일이 있음: " + g("diff", "--name-only", "HEAD", "--", *TRACK).stdout.replace("\n", " "))
    first = g("log", "--diff-filter=A", "--format=%H", "--", "docs/evidence_cd.md").stdout.split()[-1]
    remote = g("branch", "-r", "--contains", first).stdout.split()
    if not remote:
        raise SystemExit(f"예측 커밋 {first[:7]} 이 원격에 없음 (push 안 됨)")

    def part(txt):
        return "\n".join(txt.split(a, 1)[1].split(b, 1)[0] for a, b in FROZEN)

    same = part(g("show", f"{first}:docs/evidence_cd.md").stdout) == part(open("docs/evidence_cd.md").read())
    code = g("log", "-1", "--format=%H", "--", "scripts/strength_match.py", "scripts/composition_analysis.py").stdout.strip()
    return dict(prediction_commit=first, on_remote=" ".join(remote), frozen_sections_unchanged=same, code_commit=code,
                code_on_remote=bool(g("branch", "-r", "--contains", code).stdout.strip()))


def add_outcomes(C, tag, mock=False):
    """쌍마다 정답 Yes 묶음과 정답 No 묶음의 공동 판단 점수를 붙인다. 열: y_<질문>, n_<질문> (Δ = y − n)"""
    C = C.copy()
    if mock:      # 판정 로직 확인용 가짜 점수: All·NotAll 은 d/N, Any·None 은 N 과 거의 무관
        rng = np.random.default_rng(0)
        for q in QS:
            dl = np.where(C.kind == "A", C.d / C.N, 0.6 * C.d * C.N ** -0.15) + rng.normal(0, 0.5, len(C))
            C[f"y_{q}"], C[f"n_{q}"] = dl / 2, -dl / 2
        return C
    for q in QS:
        C[f"y_{q}"], C[f"n_{q}"] = np.nan, np.nan
    for S in SEEDS:
        rd = lambda p: pd.read_csv(p).drop_duplicates("qid").set_index("qid")["m"].astype(float)  # noqa: E731
        t, p = rd(f"{R}/vanilla/coco2017_s{S}_e1_test_{tag}.csv"), rd(f"results/polarity/raw/pol_s{S}_main_e1_{tag}.csv")
        for i in C.index[C.seed == S]:
            one, ext = C.qid_one[i], C.qid_ext[i]
            if C.kind[i] == "A":       # one = 한 장 없음, ext = 모두 있음
                C.loc[i, ["y_All", "n_All"]] = t[ext], t[one]
                C.loc[i, ["y_NotAll", "n_NotAll"]] = p[one + "__notall_a"], p[ext + "__notall_a"]
            else:                      # one = 한 장 있음, ext = 모두 없음
                C.loc[i, ["y_Any", "n_Any"]] = t[one], p[ext + "__any"]
                C.loc[i, ["y_None", "n_None"]] = p[ext + "__none_a"], p[one + "__none_a"]
    for q in QS:
        side = C.kind == KIND[q]
        if C.loc[side, [f"y_{q}", f"n_{q}"]].isna().any().any():
            raise SystemExit(f"{tag} {q}: 빠진 점수가 있음")
    return C


def auc(y, n):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([y, n]))
    return float((r[:len(y)].sum() - len(y) * (len(y) + 1) / 2) / (len(y) * len(n)))


def gamma_from(means):
    Ns = sorted(means)
    return -np.polyfit(np.log(Ns), np.log([max(means[n], 1e-6) for n in Ns]), 1)[0]


def stats(V, ia, ib, adjust):
    """V: 열 배열 사전. ia, ib: A 쪽, B 쪽 행 번호 (중복 허용). 반환: γ 4개, G1, G2, G, N별 평균 Δ·w, w(8)/w(2)"""
    out, mean = {}, {}
    for q in QS:
        ix = ia if KIND[q] == "A" else ib
        dl, Nq, d = V[f"dl_{q}"][ix], V["N"][ix], V["d"][ix]
        ok = d >= D_MIN
        mean[q] = {n: dl[Nq == n].mean() for n in NS}
        w = {n: (dl[ok & (Nq == n)] / d[ok & (Nq == n)]).mean() for n in NS}
        for n in NS:
            out[f"dl{n}_{q}"], out[f"w{n}_{q}"] = mean[q][n], w[n]
        out[f"w82_{q}"] = w[8] / w[2]
    for q in QS:
        out[f"g_{q}"] = gamma_from(mean[q])
    out["G1"], out["G2"] = out["g_All"] - out["g_Any"], out["g_NotAll"] - out["g_None"]
    out["G"] = (out["G1"] + out["G2"]) / 2
    if adjust:      # 매칭 표본 안의 회귀 보정: N 마다 Δ ~ 종류 + 공변량 4개 (공변량은 N 칸 안에서 중심화). 보정한 γ 로 G 를 다시 낸다
        adj = {q: {} for q in QS}
        for qa, qb in (("All", "Any"), ("NotAll", "None")):
            for n in NS:
                a, b = ia[V["N"][ia] == n], ib[V["N"][ib] == n]
                X = V["X"][np.concatenate([a, b])]
                X = X - X.mean(0)
                y = np.concatenate([V[f"dl_{qa}"][a], V[f"dl_{qb}"][b]])
                k = np.concatenate([np.ones(len(a)), np.zeros(len(b))])
                coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(y)), k, X]), y, rcond=None)
                adj[qa][n], adj[qb][n] = coef[0] + coef[1], coef[0]
        g = {q: gamma_from(adj[q]) for q in QS}
        out["G1_adj"], out["G2_adj"] = g["All"] - g["Any"], g["NotAll"] - g["None"]
        out["G_adj"] = (out["G1_adj"] + out["G2_adj"]) / 2
    return out


def boot(V, ia, ib, adjust, mode, seed=1):
    """재추출 CI.
    unit : 매칭 단위(A 쌍, B 쌍)를 N 안에서 재추출 (매칭 표본)
    side : A 쌍과 B 쌍을 N 안에서 따로 재추출 (전체 표본)
    class: 20개 클래스를 재추출하고 뽑힌 클래스의 A 쌍과 B 쌍을 모두 넣는다 (A·B 같은 뽑기). 같은 (클래스, 사진)의 재사용은
           쌍 사이·seed 사이·A·B 사이 모두 클래스 안에서만 일어나므로 이 재추출이 그 의존성을 담는다"""
    rng = np.random.default_rng(seed)
    Na, Nb = V["N"][ia], V["N"][ib]
    res = []
    if mode == "class":
        ca, cb = V["cls"][ia], V["cls"][ib]
        classes = np.unique(np.r_[ca, cb])
        ga = {c: ia[ca == c] for c in classes}
        gb = {c: ib[cb == c] for c in classes}
    for _ in range(NB):
        if mode == "unit":
            sel = np.concatenate([rng.choice(np.flatnonzero(Na == n), (Na == n).sum()) for n in NS])
            xa, xb = ia[sel], ib[sel]
        elif mode == "side":
            xa = np.concatenate([rng.choice(ia[Na == n], (Na == n).sum()) for n in NS])
            xb = np.concatenate([rng.choice(ib[Nb == n], (Nb == n).sum()) for n in NS])
        else:
            dr = rng.choice(classes, len(classes))
            xa, xb = np.concatenate([ga[c] for c in dr]), np.concatenate([gb[c] for c in dr])
            if any((V["N"][xa] == n).sum() < 3 or (V["N"][xb] == n).sum() < 3 for n in NS):
                continue
        res.append(stats(V, xa, xb, adjust))
    B = pd.DataFrame(res)
    return {k: tuple(np.nanpercentile(B[k], [2.5, 97.5])) for k in B.columns}


def balance(C, ia, ib, full_a, full_b, model, name):
    """균형 점검: 공변량 SMD (전체·N별), seed·클래스·자리 분포의 A−B 차이, 전체 대비 집중도, 유지율"""
    a, b = C.loc[ia], C.loc[ib]
    fa, fb = C.loc[full_a], C.loc[full_b]
    r = dict(model=model, sample=name)
    for c in COV["L2"] + ["d"]:
        r[f"smd_{c}"] = (a[c].mean() - b[c].mean()) / np.sqrt((fa[c].var() + fb[c].var()) / 2)
        for n in NS:
            r[f"mean_{c}_N{n}_A"], r[f"mean_{c}_N{n}_B"] = a[a.N == n][c].mean(), b[b.N == n][c].mean()
    for n in NS:
        r[f"keep_N{n}"] = (a.N == n).sum() / (fa.N == n).sum()
    for v, f in (("seed", lambda x: x.seed), ("cls", lambda x: x.cls), ("pos", lambda x: [pos_bin(p, n) for p, n in zip(x.pos, x.N)])):
        pa, pb = pd.Series(f(a)).value_counts(normalize=True), pd.Series(f(b)).value_counts(normalize=True)
        pf = pd.Series(list(f(fa)) + list(f(fb))).value_counts(normalize=True)
        pm = pd.Series(list(f(a)) + list(f(b))).value_counts(normalize=True)
        r[f"diff_{v}"] = float((pa.reindex(pf.index, fill_value=0) - pb.reindex(pf.index, fill_value=0)).abs().max())
        conc = pm.reindex(pf.index, fill_value=0) / pf
        r[f"conc_{v}_max"], r[f"conc_{v}_min"] = float(conc.max()), float(conc.min())
        r[f"conc_{v}_argmax"], r[f"conc_{v}_argmin"] = str(conc.idxmax()), str(conc.idxmin())
    return r


def common_support(C, ia, ib):
    a, b = C.loc[ia], C.loc[ib]
    out = {}
    for c in COV["L2"]:
        lo, hi = max(a[c].min(), b[c].min()), min(a[c].max(), b[c].max())
        out[c] = (lo, hi, a[c].between(lo, hi).mean(), b[c].between(lo, hi).mean())
    inside = lambda x: np.all([x[c].between(out[c][0], out[c][1]) for c in COV["L2"]], axis=0)  # noqa: E731
    out["all4"] = (np.nan, np.nan, inside(a).mean(), inside(b).mean())
    return out


def run(out_dir, mock=False):
    os.makedirs(out_dir, exist_ok=True)
    L, rows, bal = [], [], []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        L.append(s)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    if mock:
        say("모의 점수 (판정 로직 확인용). 커밋 확인을 하지 않는다")
    else:
        vc = verify_commit()
        say(f"실제 점수. 예측 커밋 {vc['prediction_commit']} (원격: {vc['on_remote']}), 예측·기준 절이 그 커밋과 같음: "
            f"{vc['frozen_sections_unchanged']}, 분석 코드 커밋 {vc['code_commit'][:7]} (원격: {vc['code_on_remote']})")
        if not vc["frozen_sections_unchanged"]:
            raise SystemExit("예측·기준 절이 예측 커밋 뒤에 바뀜")
    for tag, C0 in load_cov().items():
        C = add_outcomes(C0, tag, mock).reset_index(drop=True)
        C["pbin"] = [pos_bin(p, n) for p, n in zip(C.pos, C.N)]
        V = dict(N=C.N.to_numpy(), d=C.d.to_numpy(), cls=C.cls.to_numpy(), X=C[COV["L2"]].to_numpy())
        for q in QS:
            V[f"dl_{q}"] = (C[f"y_{q}"] - C[f"n_{q}"]).to_numpy()
        FA, FB = np.flatnonzero((C.kind == "A") & C.ok), np.flatnonzero((C.kind == "B") & C.ok)
        cs = common_support(C, FA, FB)
        say(f"\n################ {MODELS[tag]}: 공통 지지 영역 (A·B 범위의 겹침, 그 안에 드는 비율 A / B)")
        say("  " + " | ".join(f"{c} [{v[0]:.2f}, {v[1]:.2f}] {v[2]:.0%} / {v[3]:.0%}" for c, v in cs.items() if c != "all4")
            + f" | 네 공변량 모두 안 {cs['all4'][2]:.0%} / {cs['all4'][3]:.0%}")
        S_ = {"전체": (FA, FB, "side")}
        for name, (lev, by, cal, pos) in SAMPLES.items():
            pr = np.array(match(C, COV[lev], cal, by, pos), dtype=int).reshape(-1, 2)
            S_[name] = (pr[:, 0], pr[:, 1], "unit")
        ia, ib = S_["L2"][0], S_["L2"][1]
        keep = (C.e_dec.to_numpy()[ia] > 0) & (C.e_dec.to_numpy()[ib] > 0)
        S_["L2-정방향"] = (ia[keep], ib[keep], "unit")
        for name, (ia, ib, mode) in S_.items():
            nN = {n: int((V["N"][ia] == n).sum()) for n in NS}
            r = dict(model=MODELS[tag], sample=name, **{f"n{n}": v for n, v in nN.items()},
                     judgeable=min(nN.values()) >= MIN_PAIRS and min(int((V["N"][ib] == n).sum()) for n in NS) >= MIN_PAIRS)
            bal.append(balance(C, ia, ib, FA, FB, MODELS[tag], name))
            if r["judgeable"]:
                adj = name.startswith("L2")
                st = stats(V, ia, ib, adj)
                ci, cc = boot(V, ia, ib, adj, mode), boot(V, ia, ib, adj, "class")
                for k, v in st.items():
                    r[k], (r[k + "_lo"], r[k + "_hi"]), (r[k + "_clo"], r[k + "_chi"]) = v, ci[k], cc[k]
                for q in QS:
                    ix = ia if KIND[q] == "A" else ib
                    r[f"auc_{q}"] = auc(C[f"y_{q}"].to_numpy()[ix], C[f"n_{q}"].to_numpy()[ix])
            rows.append(r)
        print(MODELS[tag], "done", file=sys.stderr)
    T, Bal = pd.DataFrame(rows), pd.DataFrame(bal)
    T.to_csv(f"{out_dir}/results.csv", index=False)
    Bal.to_csv(f"{out_dir}/balance.csv", index=False)
    f3 = lambda r, k: f"{r[k]:.2f} [{r[k + '_lo']:.2f}, {r[k + '_hi']:.2f}]" if pd.notna(r.get(k)) else "판정 불가"  # noqa: E731
    say("\n######## 균형 점검: 매칭 뒤 공변량 SMD (A − B, 분모는 전체 표본의 sd), seed·클래스·자리 비율의 A−B 최대 차이, "
        "전체 대비 집중도(매칭 표본 비율 ÷ 전체 비율의 최대·최소), N별 유지율")
    for name in ["전체"] + list(SAMPLES) + ["L2-정방향"]:
        sub = Bal[Bal["sample"] == name]
        say(f"-- {name}")
        say(pd.DataFrame([{"모델": b["model"], **{f"SMD {c}": f"{b['smd_' + c]:+.2f}" for c in COV["L2"] + ['d']},
                           "seed 차": f"{b['diff_seed']:.2f}", "클래스 차": f"{b['diff_cls']:.2f}", "자리 차": f"{b['diff_pos']:.2f}",
                           "클래스 집중": f"{b['conc_cls_max']:.2f} ({b['conc_cls_argmax']}) / {b['conc_cls_min']:.2f} ({b['conc_cls_argmin']})",
                           "자리 집중": f"{b['conc_pos_max']:.2f} ({b['conc_pos_argmax']}) / {b['conc_pos_min']:.2f}",
                           "유지율 N=2/4/6/8": "/".join(f"{b[f'keep_N{n}']:.2f}" for n in NS)} for _, b in sub.iterrows()]).to_string(index=False))
    say("\n######## 주 분석 L2: N별 공변량 평균 (A / B)")
    for _, b in Bal[Bal["sample"] == "L2"].iterrows():
        say(f"{b['model']:15s} " + " | ".join(f"{c} " + " ".join(f"{b[f'mean_{c}_N{n}_A']:.1f}/{b[f'mean_{c}_N{n}_B']:.1f}" for n in NS)
                                              for c in COV["L2"]))
    for name in ["전체"] + list(SAMPLES) + ["L2-정방향"]:
        say(f"\n######## {name}: 쌍 수 N=2/4/6/8, γ [95% CI], G1 = γ(All) − γ(Any), G2 = γ(NotAll) − γ(None)")
        sub = T[T["sample"] == name]
        say(pd.DataFrame([{"모델": r["model"], "쌍": f"{r['n2']}/{r['n4']}/{r['n6']}/{r['n8']}", **{q: f3(r, f"g_{q}") for q in QS},
                           "G1": f3(r, "G1"), "G2": f3(r, "G2")} for _, r in sub.iterrows()]).to_string(index=False))
        say("  정규화 민감도 w = Δ / d (d ≥ 1): N = 2 / 4 / 6 / 8, 그리고 w(8)/w(2) [95% CI]")
        for _, r in sub.iterrows():
            if pd.isna(r.get("g_All")):
                continue
            say(f"  {r['model']:15s} " + " | ".join(f"{q} " + " ".join(f"{r[f'w{n}_{q}']:.3f}" for n in NS) + f" ({f3(r, f'w82_{q}')})"
                                                  for q in QS))
        say("  AUC: " + " | ".join(f"{r['model']} " + " ".join(f"{q} {r[f'auc_{q}']:.3f}" for q in QS)
                                    for _, r in sub.iterrows() if pd.notna(r.get("auc_All"))))
    F, P = T[T["sample"] == "전체"].set_index("model"), T[T["sample"] == "L2"].set_index("model")
    L1 = T[T["sample"] == "L1"].set_index("model")
    say("\n######## 주 분석 L2 (회귀 보정): 유지율 r = G(L2 보정) / G(전체). CI 는 매칭 단위 재추출, 괄호는 클래스 단위 재추출")
    jud = []
    for m in P.index:
        p, f = P.loc[m], F.loc[m]
        if not p.judgeable:
            say(f"{m:15s} 판정 불가 (칸 최소 {min(p.n2, p.n4, p.n6, p.n8)}쌍)")
            continue
        rr = p.G_adj / f.G
        jud.append(dict(model=m, r=rr, lo=p.G_adj_lo, clo=p.G_adj_clo))
        say(f"{m:15s} G 전체 {f.G:.2f} [{f.G_lo:.2f}, {f.G_hi:.2f}] | L2 {p.G:.2f} [{p.G_lo:.2f}, {p.G_hi:.2f}] | L2 보정 {p.G_adj:.2f} "
            f"[{p.G_adj_lo:.2f}, {p.G_adj_hi:.2f}] ([{p.G_adj_clo:.2f}, {p.G_adj_chi:.2f}]) | r = {rr:.2f}")
    J = pd.DataFrame(jud)
    keep = int(((J.r >= 0.67) & (J.lo > 0)).sum()) if len(J) else 0
    part = int(((J.r >= 0.33) & (J.r < 0.67)).sum()) if len(J) else 0
    gone = int(((J.r < 0.33) | (J.lo <= 0)).sum()) if len(J) else 0
    verdict = ("판정 불가" if len(J) < 3 else "비대칭 유지" if keep >= 4 else "일부 감소" if part >= 3
               else "대부분 감소·소실" if gone >= 3 else "모델마다 갈림")
    say(f"전체 판정: {verdict} (유지 {keep}, 일부 감소 {part}, 감소·소실 {gone}, 판정 가능 {len(J)})")
    if len(J):
        kc = int(((J.r >= 0.67) & (J.clo > 0)).sum())
        say(f"클래스 단위 재추출 CI 로 바꾸면 유지 {kc}개" + (" -> 판정이 바뀌므로 '쌍 재추출에서만 성립'으로 적는다" if (kc >= 4) != (keep >= 4) else ""))
    say("\n######## 사전 예측 판정 (P121–P124, P126 은 보정하지 않은 L2, P125 는 3절 기준)")
    ok = P[P.judgeable]
    c = int(((ok.G1_lo > 0) & (ok.G1 >= 0.5 * F.loc[ok.index].G1)).sum())
    say(f"P121 G1: CI 하한 > 0 이고 전체의 50% 이상: {c}/5 -> {'맞음' if c >= 4 else '틀림'} (기준 4개 이상)")
    c = int(((ok.G2_lo > 0) & (ok.G2 >= 0.5 * F.loc[ok.index].G2)).sum())
    say(f"P122 G2: {c}/5 -> {'맞음' if c >= 4 else '틀림'}")
    four = [m for m in ok.index if m != "Qwen3-VL-8B"]
    c1, c2 = int((ok.loc[four].w82_All <= 0.45).sum()), int((ok.w82_Any >= 0.55).sum())
    say(f"P123 w(8)/w(2): All ≤ 0.45 {c1}/4 (기준 넷 모두), Any ≥ 0.55 {c2}/5 (기준 4) -> {'맞음' if c1 == 4 and c2 >= 4 else '틀림'}")
    c1 = int(((L1.g_All - F.g_All).abs() <= 0.3).sum())
    c2 = int(((ok.g_All - F.loc[ok.index].g_All).abs() <= 0.3).sum())
    say(f"P124 |γ(All, 매칭) − γ(All, 전체)| ≤ 0.3: L1 {c1}/5, L2 {c2}/5 -> {'맞음' if c1 >= 4 and c2 >= 4 else '틀림'}")
    say(f"P125 전체 판정이 '비대칭 유지': {'맞음' if verdict == '비대칭 유지' else '틀림'} ({verdict})")
    if len(ok):
        say(f"P126 (확신 낮음) L2 의 G 가 가장 작은 모델: {ok.G.idxmin()} -> {'맞음' if ok.G.idxmin() == 'Qwen3-VL-8B' else '틀림'}")
    open(f"{out_dir}/report.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    cmd, out = sys.argv[1], sys.argv[2]
    if cmd == "support":
        support(out)
    elif cmd == "mock":            # 가짜 점수로 판정 로직만 확인한다 (공동 판단 점수 파일은 열지 않는다)
        run(out, mock=True)
    elif cmd == "run":
        if os.environ.get("EVIDENCE_CD_COMMITTED") != "1":
            raise SystemExit("본 분석은 사전 예측을 커밋·push 한 뒤에만 돌린다. 확인했으면 EVIDENCE_CD_COMMITTED=1 을 붙인다")
        run(out)
