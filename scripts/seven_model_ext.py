"""docs/seven_model_ext.md 의 분석: 부록 항목을 7개 모델로 넓힌다 (CPU, 기존 스크립트의 함수를 불러 쓴다. 기존 스크립트와 출력은 바꾸지 않는다).
레포 루트에서:  .venv/bin/python scripts/seven_model_ext.py {strength|position|rules|students|aux|extn|table5} <out_dir>
  strength  2-1 증거 강도 매칭 (scripts/strength_match.py 의 run 을 모델 목록만 바꿔 부른다)
  position  2-2 자리 효과 (새로 짠 계산 + scripts/mean_check.py 의 t5)
  rules     2-3 다른 집계 규칙의 R² (scripts/mean_check.py 의 t4)
  students  3절 학생의 극성 결과를 분할 합쳐서 (scripts/polarity_analysis.py 의 함수), P230–P233 판정
  aux       4절 보조 문형, P234–P235 판정
  extn      5절 큰 N 외삽 (scripts/gamma_fit_check.py 의 함수), P236–P240 판정
  table5    9절 표 5 의 학습 목표 비교를 분할 합쳐서 (src.dab_eval 의 boot), P241–P245 판정
기본 출력 폴더: results/coco2017_custom/analysis/seven_model_ext (strength 는 그 아래 strength/)
재현 관문: strength·position·rules 는 기존 5개 모델의 값이 결과 문서와 같은지 먼저 찍고, 같을 때만 새 두 모델의 값을 찍는다.
students·aux·extn·table5 는 GPU 결과 파일이 다 있을 때만 예측을 판정한다. 없는 대상은 건너뛴다.
이 파일은 GPU 결과(3–5절, 9절)를 보기 전에 커밋한다. 이미 있는 자료(7B 분할 1 학생, 5개 모델 보조 문형, 3개 모델 큰 N,
분할 1 의 M1-Min 학생·CE SFT)로 기존 값이 재현되는 것만 확인했다.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
R = "results/coco2017_custom/raw"
OLD5 = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B", "internvl8b": "InternVL3-8B",
        "llavaov7b": "LLaVA-OV-7B"}
NEW2 = {"idefics3": "Idefics3-8B", "gemma4": "Gemma 4 12B"}
ALL7 = {**OLD5, **NEW2}
SEEDS = (1, 2, 3)
NS = (2, 4, 6, 8)
NB = int(os.environ.get("NB", 2000))
L = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    L.append(s)


def mean_check_defs(out):
    os.environ["OUT"] = out          # 정의부가 OUT 폴더를 만든다. 레포 폴더를 건드리지 않게 임시 폴더로 돌린다
    full = open("scripts/mean_check.py").read()
    head, rest = full.split("# ------------------------------------------------------------------ 자료")
    body = rest[rest.index("def pairs("):rest.index("rng = np.random.default_rng(0)\nRES = {}")]   # 자료 읽기와 실행부는 뺀다
    src = head + "\n\n" + body
    ns = {"__name__": "mean_check_defs"}
    exec(compile(src, "mean_check_defs", "exec"), ns)
    ns["MODELS"] = list(ALL7)
    ns["MNAME"].update(ALL7)
    return ns


# ---------------------------------------------------------------- 2-1
def strength(out):
    import strength_match as sm
    sm.MODELS = dict(ALL7)           # 새 두 모델을 뒤에 붙인다. boot 는 호출마다 default_rng(1) 이라 기존 값이 바뀌지 않는다
    sm.NB = NB
    sm.run(out)
    new, old = pd.read_csv(f"{out}/results.csv"), pd.read_csv("results/evidence_cd/c_main/results.csv")
    key = ["model", "sample"]
    m = old.merge(new, on=key, suffixes=("_old", "_new"))
    cols = [c for c in old.columns if c not in key and pd.api.types.is_numeric_dtype(old[c])]
    worst = max(float((m[c + "_old"].astype(float) - m[c + "_new"].astype(float)).abs().max(skipna=True)) for c in cols)
    print(f"\n[재현 관문] 기존 5개 모델 {len(m)}행 × 숫자 열 {len(cols)}개: 기존 results.csv 와의 최대 차이 {worst:.2e}")


# ---------------------------------------------------------------- 2-2
def all_pairs(tag):
    rows = []
    for S in SEEDS:
        Q = pd.DataFrame([json.loads(l) for l in open(f"data/splits/coco2017_seed{S}/test.jsonl")]).set_index("qid")
        m = pd.read_csv(f"{R}/vanilla/coco2017_s{S}_e1_test_{tag}.csv").drop_duplicates("qid").set_index("qid")["m"].astype(float)
        Q["m"] = m.reindex(Q.index)
        F = Q[Q.qtype.str.startswith("forall")]
        assert F.m.notna().all(), (tag, S)
        for pid, g in F.groupby("pair_id"):
            assert len(g) == 2
            y, n = g[g.answer == "Yes"].iloc[0], g[g.answer == "No"].iloc[0]
            j, N = int(n.absent_positions[0]), int(y.N)
            rows.append(dict(seed=S, cls=y.cls, N=N, j=j, r=N - 1 - j, rel=j / (N - 1), delta=y.m - n.m))
    return pd.DataFrame(rows)


def reg(P):
    X = np.column_stack([np.ones(len(P)), np.log2(P.N.to_numpy(float)), P.rel.to_numpy(float)])
    c, *_ = np.linalg.lstsq(X, P.delta.to_numpy(float), rcond=None)
    return c[1], c[2]


def gam(mu):
    ns = sorted(mu)
    return -np.polyfit(np.log(ns), np.log([max(mu[n], 1e-6) for n in ns]), 1)[0]


def g_last(P):
    D = P[P.r == 0]
    return gam({n: D.delta[D.N == n].mean() for n in NS})


def g_last2(P):
    """끝에서 두 자리, 자리별 절편 + 공통 기울기"""
    rows = [(r, n, P.delta[(P.r == r) & (P.N == n)].mean()) for r in (0, 1) for n in NS]
    X = np.array([[1.0 if r == 0 else 0.0, 1.0 if r == 1 else 0.0, np.log(n)] for r, n, _ in rows])
    y = np.log([max(v, 1e-6) for _, _, v in rows])
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    return -c[2]


def resample(P, rng):
    idx = np.concatenate([rng.choice(np.flatnonzero(P.N.to_numpy() == n), int((P.N == n).sum())) for n in NS])
    return P.iloc[idx]


def position(out):
    ns = mean_check_defs(out)
    want = {"qwen3b": (-0.82, 0.49, 0.67, 0.80, 1.43), "qwen7b": (-1.88, 3.18, 0.60, 0.39, 2.44),
            "qwen3vl8b": (-4.87, 3.16, 0.25, 0.26, 1.12), "internvl8b": (-3.18, 2.22, 0.67, 0.73, 1.40),
            "llavaov7b": (-1.29, 0.69, 1.00, 0.95, 1.31)}
    rows, gate = [], True
    for tag, name in ALL7.items():
        P = all_pairs(tag)
        rng = np.random.default_rng(0)
        g_all = gam({n: P.delta[P.N == n].mean() for n in NS})
        b_n, b_p = reg(P)
        gl, gl2 = g_last(P), g_last2(P)
        B = []
        for _ in range(NB):
            D = resample(P, rng)
            B.append((*reg(D), g_last(D), g_last2(D)))
        B = np.array(B)
        ci = lambda k: (np.percentile(B[:, k], 2.5), np.percentile(B[:, k], 97.5))  # noqa: E731
        Q = pd.concat([ns["load"](tag, S, "m1") for S in SEEDS])
        t5 = ns["t5"](Q, "m_van", np.random.default_rng(0))
        last = P[P.r == 0]
        d8 = [P.delta[(P.N == 8) & (P.r == r)].mean() for r in range(8)]
        row = dict(model=name, n_pairs=len(P), gamma=g_all, g_last=gl, g_last_lo=ci(2)[0], g_last_hi=ci(2)[1],
                   g_last2=gl2, g_last2_lo=ci(3)[0], g_last2_hi=ci(3)[1], b_log2N=b_n, b_log2N_lo=ci(0)[0], b_log2N_hi=ci(0)[1],
                   b_pos=b_p, b_pos_lo=ci(1)[0], b_pos_hi=ci(1)[1], w_ratio=t5["ratio"][0], w_ratio_lo=t5["ratio"][1][0],
                   w_ratio_hi=t5["ratio"][1][1], **{f"n_last_N{n}": int((last.N == n).sum()) for n in NS},
                   **{f"last_delta_N{n}": last.delta[last.N == n].mean() for n in NS},
                   d8_last=d8[0], d8_min=min(d8), d8_first=d8[7])
        rows.append(row)
        if tag in want:
            got = (b_n, b_p, gl, gl2, t5["ratio"][0])
            dev = max(abs(a - b) for a, b in zip(got, want[tag]))
            ok = dev <= 0.0151
            gate &= ok
            print(f"[재현 관문] {name:15s} " + " / ".join(f"{a:+.2f}" for a in got) + "  (문서 " +
                  " / ".join(f"{b:+.2f}" for b in want[tag]) + f")  최대 차이 {dev:.3f} -> {'같음' if ok else '다름'}", flush=True)
        if tag == "qwen7b":
            print("    7B N=8 자리별 평균 Δ (마지막 자리부터): " + " / ".join(f"{v:.2f}" for v in d8) +
                  "  (문서 3.20 / 1.82 / 1.06 / 0.98 / 0.65 / 0.38 / 0.35 / 1.56)", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(f"{out}/position.csv", index=False)
    if not gate:
        print("재현 관문 실패 -> 새 두 모델의 값을 찍지 않는다 (position.csv 에는 저장됨)")
        T = T[T.model.isin(OLD5.values())]
    f = lambda r, k: f"{r[k]:+.2f} [{r[k + '_lo']:+.2f}, {r[k + '_hi']:+.2f}]"  # noqa: E731
    say("######## 자리 효과 (기본 test 의 All 최소 쌍, 분할 3개 합침, 쌍 재추출 %d회)" % NB)
    say(pd.DataFrame([{"모델": r["model"], "γ 전체": f"{r['gamma']:.2f}", "γ 마지막 자리만": f(r, "g_last"),
                       "γ 끝에서 두 자리": f(r, "g_last2"), "log₂N 계수": f(r, "b_log2N"), "상대 자리 계수": f(r, "b_pos"),
                       "가중치 비 (뒤÷앞)": f"{r['w_ratio']:.2f} [{r['w_ratio_lo']:.2f}, {r['w_ratio_hi']:.2f}]",
                       "마지막 자리 쌍 N=2/4/6/8": "/".join(str(r[f"n_last_N{n}"]) for n in NS),
                       "마지막 자리 Δ N=2→8": f"{r['last_delta_N2']:.2f} → {r['last_delta_N8']:.2f}",
                       "N=8 Δ 마지막/최소/첫": f"{r['d8_last']:.2f} / {r['d8_min']:.2f} / {r['d8_first']:.2f}"}
                      for _, r in T.iterrows()]).to_string(index=False))
    say(f"보고: 마지막 자리 γ 의 CI 하한 > 0 인 모델 {int((T.g_last_lo > 0).sum())}/{len(T)}, "
        f"log₂N 계수 CI 가 0 을 포함하지 않는 모델 {int(((T.b_log2N_hi < 0) | (T.b_log2N_lo > 0)).sum())}/{len(T)}, "
        f"상대 자리 계수 CI 하한 > 0 인 모델 {int((T.b_pos_lo > 0).sum())}/{len(T)}")
    open(f"{out}/position_report.txt", "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- 2-3
def rules(out):
    ns = mean_check_defs(out)
    want = {"qwen3b": (.590, .568, .396, .386, .617), "qwen7b": (.579, .530, .337, .382, .579),
            "qwen3vl8b": (.633, .631, .489, .614, .681), "internvl8b": (.707, .584, .391, .492, .707),
            "llavaov7b": (.648, .598, .385, .443, .648)}
    keys = ["logit 평균", "확률 평균", "확률 곱", "min", "최적 softmin"]
    rows, gate = [], True
    for tag, name in ALL7.items():
        Q = pd.concat([ns["load"](tag, S, "m1") for S in SEEDS])
        r = ns["t4"](Q, "m_van")
        sd = float(np.std(np.concatenate([np.array(e, float) for e in Q[Q.family == "forall"].E])))
        rows.append(dict(model=name, **{k: r[k] for k in keys}, beta_raw=r["최적 β (원시)"], beta_norm=r["최적 β (원시)"] * sd,
                         gain_softmin=r["최적 softmin"] - r["logit 평균"], prod_minus_mean=r["확률 곱"] - r["logit 평균"]))
        if tag in want:
            dev = max(abs(r[k] - w) for k, w in zip(keys, want[tag]))
            ok = dev <= 0.00051
            gate &= ok
            print(f"[재현 관문] {name:15s} " + " / ".join(f"{r[k]:.3f}" for k in keys) + f"  최대 차이 {dev:.4f} -> {'같음' if ok else '다름'}",
                  flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(f"{out}/rules.csv", index=False)
    if not gate:
        print("재현 관문 실패 -> 새 두 모델의 값을 찍지 않는다 (rules.csv 에는 저장됨)")
        T = T[T.model.isin(OLD5.values())]
    say("######## Joint 의 All 점수를 단일 사진 점수의 집계 하나로 맞춘 R² (분할 × N 절편, 분할 3개)")
    say(T.round(3).to_string(index=False))
    say(f"보고: 확률 곱 < logit 평균 인 모델 {int((T.prod_minus_mean < 0).sum())}/{len(T)}, "
        f"softmin 이득 ≤ .03 인 모델 {int((T.gain_softmin <= 0.03).sum())}/{len(T)}")
    open(f"{out}/rules_report.txt", "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- 3절: 학생의 극성 결과 (분할 합침), P230–P233
STU_MODELS = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "internvl8b": "InternVL3-8B"}
STU = {"both": "min-target", "both_m2mean": "mean-target"}
CELL4 = {"all": "All", "notall_a": "NotAll", "any": "Any", "none_a": "None"}
POL_RAW = "results/polarity/raw"


def _cell(D, qf):
    return D[(D.qform == qf) & (D.role == "main")]


def _seed_auc(c, auc):
    return float(np.mean([auc(g.m, g.yes) for _, g in c.groupby("seed")]))


def _paired_auc(Da, Db, qf, auc, rng):
    """분할마다 AUC(a) − AUC(b) 를 내고 분할 평균. 쌍(pol_pair)을 분할 안에서 재추출하고 두 대상에 같은 표본을 쓴다"""
    a = _cell(Da, qf).set_index(["seed", "qid"])
    b = _cell(Db, qf).set_index(["seed", "qid"]).loc[a.index]
    per = []
    for S in sorted(a.index.get_level_values(0).unique()):
        x, y = a.xs(S), b.xs(S)
        idx = [np.asarray(v) for _, v in pd.Series(np.arange(len(x)), index=x.pol_pair.to_numpy()).groupby(level=0)]
        per.append((x.m.to_numpy(), y.m.to_numpy(), x.yes.to_numpy(), idx))
    pt = float(np.mean([auc(am, yy) - auc(bm, yy) for am, bm, yy, _ in per]))
    bs = []
    for _ in range(NB):
        d = []
        for am, bm, yy, idx in per:
            sel = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
            d.append(auc(am[sel], yy[sel]) - auc(bm[sel], yy[sel]))
        bs.append(np.mean(d))
    return pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _paired_gamma(Da, Db, qf, pa, rng):
    """같은 최소 쌍에서 γ(a) − γ(b). N 칸 안에서 쌍을 재추출하고 두 대상에 같은 표본을 쓴다"""
    k = ["seed", "pol_pair", "N"]
    J = pa.pair_delta(_cell(Da, qf)).merge(pa.pair_delta(_cell(Db, qf)), on=k, suffixes=("_a", "_b"))
    ga = {n: J.delta_a[J.N == n].to_numpy() for n in pa.NS}
    gb = {n: J.delta_b[J.N == n].to_numpy() for n in pa.NS}
    pt = pa.gamma(ga) - pa.gamma(gb)
    bs = []
    for _ in range(NB):
        ix = {n: rng.integers(0, len(ga[n]), len(ga[n])) for n in pa.NS}
        bs.append(pa.gamma({n: ga[n][ix[n]] for n in pa.NS}) - pa.gamma({n: gb[n][ix[n]] for n in pa.NS}))
    bs = np.array(bs)
    ok = bs[~np.isnan(bs)]
    if np.isnan(pt) or len(ok) < 0.9 * NB:
        return pt, float("nan"), float("nan")
    return float(pt), float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))


def students(out):
    import polarity_analysis as pa
    from src.bench_mih import auc
    only = [int(x) for x in os.environ["ONLY_SEEDS"].split(",")] if os.environ.get("ONLY_SEEDS") else list(SEEDS)
    rng = np.random.default_rng(0)
    cells, diffs = [], []
    for tag, name in STU_MODELS.items():
        D = {}
        for stu in STU:
            have = [S for S in only if os.path.exists(f"{POL_RAW}/pol_s{S}_main_B_{tag}_{stu}.csv")]
            D[stu] = (pd.concat([pa.load_subject(S, tag, stu, POL_RAW, R, False) for S in have], ignore_index=True) if have else None, have)
        seeds = sorted(set(D["both"][1]) & set(D["both_m2mean"][1]))
        if not seeds:
            say(f"{name}: 학생의 극성 결과가 없음 -> 건너뜀")
            continue
        J = pd.concat([pa.load_subject(S, tag, None, POL_RAW, R, False) for S in seeds], ignore_index=True)
        subj = {"Joint": J, **{STU[k]: v[0][v[0].seed.isin(seeds)] for k, v in D.items()}}
        for sn, X in subj.items():
            for qf, cn in CELL4.items():
                c = _cell(X, qf)
                a2, a8 = (_seed_auc(c[c.N == n], auc) for n in (2, 8))
                g, lo, hi = pa.gamma_ci(pa.pair_delta(c), NB, rng)
                cells.append(dict(model=name, seeds="·".join(map(str, seeds)), subject=sn, cell=cn, n=len(c), auc=_seed_auc(c, auc),
                                  auc_N2=a2, auc_N8=a8, gamma=g, gamma_lo=lo, gamma_hi=hi, verdict=pa.verdict(lo, hi, a2, a8, g),
                                  yes_ratio=float((c.m > 0).mean())))
        for qf, cn in CELL4.items():
            for an, bn in (("min-target", "Joint"), ("mean-target", "Joint"), ("min-target", "mean-target")):
                d, dlo, dhi = _paired_auc(subj[an], subj[bn], qf, auc, rng)
                g, glo, ghi = _paired_gamma(subj[an], subj[bn], qf, pa, rng)
                diffs.append(dict(model=name, seeds="·".join(map(str, seeds)), cell=cn, a=an, b=bn, d_auc=d, d_auc_lo=dlo, d_auc_hi=dhi,
                                  d_gamma=g, d_gamma_lo=glo, d_gamma_hi=ghi))
        print(name, "done", file=sys.stderr)
    C, Df = pd.DataFrame(cells), pd.DataFrame(diffs)
    C.to_csv(f"{out}/students_cells.csv", index=False)
    Df.to_csv(f"{out}/students_diffs.csv", index=False)
    pd.set_option("display.width", 250)
    say("######## 학생의 극성 결과 (칸마다 분할 평균 AUROC, γ 는 분할을 합친 최소 쌍, 쌍 재추출 %d회)" % NB)
    say(C.round(3).to_string(index=False))
    say("\n######## 짝지은 차이 (a − b): AUROC 는 분할마다 차이를 내고 평균, γ 는 같은 쌍")
    say(Df.round(3).to_string(index=False))
    full = len(C) and all(C[C.model == m].seeds.iloc[0] == "1·2·3" for m in STU_MODELS.values() if (C.model == m).any()) \
        and C.model.nunique() == len(STU_MODELS)
    if not full:
        say("\n(3개 모델 × 분할 3개가 다 있지 않아 P230–P233 은 판정하지 않는다)")
    else:
        q = lambda cell, a, b: Df[(Df.cell == cell) & (Df.a == a) & (Df.b == b)]  # noqa: E731
        x = q("NotAll", "min-target", "Joint")
        say(f"\nP230 min-target − Joint 의 NotAll AUROC CI 하한 > 0: {int((x.d_auc_lo > 0).sum())}/3 -> {'맞음' if (x.d_auc_lo > 0).all() else '틀림'}")
        x = q("NotAll", "min-target", "mean-target")
        say(f"P231 min-target − mean-target 의 NotAll AUROC CI 하한 > 0: {int((x.d_auc_lo > 0).sum())}/3 -> {'맞음' if (x.d_auc_lo > 0).all() else '틀림'}")
        x = q("NotAll", "min-target", "Joint")
        say(f"P232 min-target − Joint 의 NotAll γ CI 상한 < 0: {int((x.d_gamma_hi < 0).sum())}/3 -> {'맞음' if (x.d_gamma_hi < 0).all() else '틀림'}")
        A = C.pivot_table(index=["model", "cell"], columns="subject", values="auc")
        A = A[A.index.get_level_values("cell").isin(["Any", "None"])]
        ok = int((A["min-target"] >= A["Joint"] - 0.01).sum() + (A["mean-target"] >= A["Joint"] - 0.01).sum())
        say(f"P233 Any·None 에서 AUROC(학생) ≥ AUROC(Joint) − .01: {ok}/12 -> {'맞음' if ok == 12 else '틀림'}")
    open(f"{out}/students_report.txt", "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- 4절: 보조 문형, P234–P235
def aux(out):
    import polarity_analysis as pa
    from src.bench_mih import auc
    rng = np.random.default_rng(0)
    rows = []
    for tag, name in ALL7.items():
        if not os.path.exists(f"{POL_RAW}/pol_s1_aux_e1_{tag}.csv"):
            say(f"{name}: 보조 문형 결과가 없음 -> 건너뜀")
            continue
        D = pa.load_subject(1, tag, None, POL_RAW, R, True)
        r = dict(model=name)
        for qf, k in (("notall_b", "notall"), ("none_b", "none")):
            c = _cell(D, qf)
            g, lo, hi = pa.gamma_ci(pa.pair_delta(c), NB, rng)
            a2, a8 = auc(c[c.N == 2].m, c[c.N == 2].yes), auc(c[c.N == 8].m, c[c.N == 8].yes)
            r.update({f"{k}_auc": auc(c.m, c.yes), f"{k}_auc_N8": a8, f"{k}_gamma": g, f"{k}_gamma_lo": lo, f"{k}_gamma_hi": hi,
                      f"{k}_verdict": pa.verdict(lo, hi, a2, a8, g)})
        r["d_gamma"], r["d_auc_N8"] = r["notall_gamma"] - r["none_gamma"], r["none_auc_N8"] - r["notall_auc_N8"]
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(f"{out}/aux.csv", index=False)
    pd.set_option("display.width", 250)
    say("######## 보조 문형 (분할 1): AUROC 전체 / N=8 / γ [CI], γ(NotAll) − γ(None), N=8 AUROC 의 None − NotAll")
    say(T.round(3).to_string(index=False))
    new = T[T.model.isin(NEW2.values())]
    if len(new) < 2:
        say("\n(Idefics3·Gemma 4 의 보조 문형이 다 있지 않아 P234–P235 는 판정하지 않는다)")
    else:
        say(f"\nP234 γ(보조 NotAll) − γ(보조 None) ≥ 0.3: {int((new.d_gamma >= 0.3).sum())}/2 -> {'맞음' if (new.d_gamma >= 0.3).all() else '틀림'}")
        say(f"P235 N=8 AUROC 의 None − NotAll ≥ .05: {int((new.d_auc_N8 >= 0.05).sum())}/2 -> {'맞음' if (new.d_auc_N8 >= 0.05).all() else '틀림'}")
    open(f"{out}/aux_report.txt", "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- 5절: 큰 N 외삽, P236–P240
def extn(out):
    import gamma_fit_check as gf
    from src.bench_mih import auc
    EXT3 = ["qwen3b", "qwen7b", "internvl8b"]
    NEW4 = ["qwen3vl8b", "llavaov7b", "idefics3", "gemma4"]
    have = [t for t in EXT3 + NEW4 if all(os.path.exists(f"{R}/vanilla/coco2017_s{S}_e1_test_extN_{t}.csv") for S in SEEDS)]
    rows, summ = [], []
    for t in have:
        rng = np.random.default_rng(0)
        P = pd.concat([gf.pairs(f"{R}/vanilla/coco2017_s{S}_e1_test_{t}.csv", S) for S in SEEDS], ignore_index=True)
        Pe = pd.concat([gf.pairs(f"{R}/vanilla/coco2017_s{S}_e1_test_extN_{t}.csv", S) for S in SEEDS], ignore_index=True)
        mu, mue = gf.cell_mean(P, gf.NS), gf.cell_mean(Pe, gf.NE)
        ok = (mu > 0).all()
        bp = np.polyfit(np.log(gf.NS), np.log(mu), 1) if ok else [np.nan, np.nan]
        be = np.polyfit(gf.NS.astype(float), np.log(mu), 1) if ok else [np.nan, np.nan]
        pred_p, pred_e = np.exp(np.polyval(bp, np.log(gf.NE))), np.exp(np.polyval(be, gf.NE))
        Bm = gf.pair_boot_mu(Pe, gf.NE, NB, rng)
        obs_ci = np.array([np.percentile(v, [2.5, 97.5]) for v in Bm.T])
        b8 = gf.pair_boot_mu(P, np.array([8]), NB, rng)[:, 0]
        ratio = Bm[:, 2] / b8
        for j, n in enumerate(gf.NE):
            rows.append(dict(model=ALL7[t], N=int(n), obs=mue[j], obs_lo=obs_ci[j, 0], obs_hi=obs_ci[j, 1], pred_power=pred_p[j],
                             in_ci_power=bool(obs_ci[j, 0] <= pred_p[j] <= obs_ci[j, 1]), pred_exp=pred_e[j],
                             in_ci_exp=bool(obs_ci[j, 0] <= pred_e[j] <= obs_ci[j, 1]), exp_below=bool(pred_e[j] < obs_ci[j, 0])))
        A = {"all8": [], "allx": [], "anyx": [], "any8": []}
        for S in SEEDS:
            T_ = pd.read_csv(f"{R}/vanilla/coco2017_s{S}_e1_test_{t}.csv").drop_duplicates("qid")
            X_ = pd.read_csv(f"{R}/vanilla/coco2017_s{S}_e1_test_extN_{t}.csv").drop_duplicates("qid")
            for nm, d, fam in (("all8", T_[T_.N == 8], "forall"), ("allx", X_, "forall"), ("any8", T_[T_.N == 8], "exists"), ("anyx", X_, "exists")):
                d = d[d.qtype.str.startswith(fam)]
                A[nm].append(auc(d.m.astype(float), d.qtype.str.endswith("_yes")))
        mall = np.concatenate([mu, mue])
        g_all = gf.gam(mall, np.concatenate([gf.NS, gf.NE])) if (mall > 0).all() else np.nan
        summ.append(dict(model=ALL7[t], gamma_2_8=gf.gam(mu, gf.NS), gamma_2_14=g_all, all_auc_N8=np.mean(A["all8"]), all_auc_ext=np.mean(A["allx"]),
                         any_auc_N8=np.mean(A["any8"]), any_auc_ext=np.mean(A["anyx"]), all_auc_ext_s1=A["allx"][0], any_auc_ext_s1=A["anyx"][0],
                         d14_over_d8=mue[2] / mu[3], ratio_lo=np.percentile(ratio, 2.5), ratio_hi=np.percentile(ratio, 97.5),
                         n_pairs_ext=len(Pe)))
    E, Sm = pd.DataFrame(rows), pd.DataFrame(summ)
    E.to_csv(f"{out}/extn_extrapolation.csv", index=False)
    Sm.to_csv(f"{out}/extn_summary.csv", index=False)
    old = pd.read_csv("results/coco2017_custom/analysis/gamma_check/extrapolation.csv") if os.path.exists(
        "results/coco2017_custom/analysis/gamma_check/extrapolation.csv") else None
    if old is not None:
        m = old.merge(E, on=["model", "N"], suffixes=("_old", "_new"))
        dev = max(float((m[c + "_old"] - m[c + "_new"]).abs().max()) for c in ("obs", "pred_power", "pred_exp"))
        dci = max(float((m[c + "_old"] - m[c + "_new"]).abs().max()) for c in ("obs_lo", "obs_hi"))
        same = int((m.in_ci_power_old == m.in_ci_power_new).sum()), int((m.in_ci_exp_old == m.in_ci_exp_new).sum())
        print(f"[재현 관문] 기존 3개 모델 {len(m)}칸: 관측·예측 점의 최대 차이 {dev:.2e}, 관측 CI 끝의 최대 차이 {dci:.3f} (난수가 다름), "
              f"'CI 안' 판정이 같은 칸 멱함수 {same[0]}/{len(m)}, 지수함수 {same[1]}/{len(m)}", flush=True)
    pd.set_option("display.width", 250)
    say("######## 큰 N 외삽: N = 2–8 로 맞춘 예측과 N = 10·12·14 의 관측 (분할 3개 합침, 쌍 재추출 %d회)" % NB)
    say(E.round(3).to_string(index=False))
    say(Sm.round(3).to_string(index=False))
    for grp, tags in (("기존 3개", EXT3), ("새 4개", NEW4)):
        e = E[E.model.isin([ALL7[t] for t in tags])]
        if len(e):
            say(f"{grp}: 멱함수 예측이 관측 CI 안 {int(e.in_ci_power.sum())}/{len(e)}, 지수함수 예측이 관측 CI 하한보다 작음 {int(e.exp_below.sum())}/{len(e)}")
    new = Sm[Sm.model.isin([ALL7[t] for t in NEW4])]
    if len(new) < 4:
        say("\n(새 4개 모델의 큰 N 결과가 다 있지 않아 P236–P240 은 판정하지 않는다)")
    else:
        e = E[E.model.isin(new.model)]
        say(f"\nP236 All AUROC(큰 N) < All AUROC(N=8): {int((new.all_auc_ext < new.all_auc_N8).sum())}/4 -> {'맞음' if (new.all_auc_ext < new.all_auc_N8).all() else '틀림'}")
        say(f"P237 Δ(14) ÷ Δ(8) 의 CI 상한 < 1: {int((new.ratio_hi < 1).sum())}/4 -> {'맞음' if (new.ratio_hi < 1).all() else '틀림'}")
        say(f"P238 지수함수 예측 < 관측 CI 하한: {int(e.exp_below.sum())}/12 -> {'맞음' if e.exp_below.sum() >= 9 else '틀림'} (기준 9칸 이상)")
        say(f"P239 멱함수 예측이 관측 CI 안: {int(e.in_ci_power.sum())}/12 -> {'맞음' if e.in_ci_power.sum() >= 8 else '틀림'} (기준 8칸 이상)")
        three = new[new.model != ALL7["idefics3"]]
        say(f"P240 Any AUROC(큰 N) ≥ .95 (Qwen3-VL, LLaVA-OV, Gemma 4): {int((three.any_auc_ext >= 0.95).sum())}/3 -> {'맞음' if (three.any_auc_ext >= 0.95).all() else '틀림'}")
    open(f"{out}/extn_report.txt", "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- 9절: 표 5 (학습 목표 비교) 분할 합침, P241–P245
METH = {"Vanilla": None, "M2-Mean": "both_m2mean", "M2-Min": "both", "M1-Mean": "both_m1mean", "M1-Min": "both_m1min", "CE SFT": "ce"}
SETS = {"test": "test", "test_extN": "큰 N", "test_unseen": "처음 보는 클래스"}


def table5(out):
    from src.dab_eval import boot
    rng = np.random.default_rng(0)
    path = lambda S, t, sp, L: (f"{R}/vanilla/coco2017_s{S}_e1_{sp}_{t}.csv" if L is None else f"{R}/b/coco2017_s{S}_B_e1_{sp}_{t}_{L}.csv")  # noqa: E731
    rows, drows = [], []
    for tag, name in STU_MODELS.items():
        for sp, spn in SETS.items():
            PT, BB = {}, {}                                   # (분할, 형식) -> 점추정, 재추출 배열
            for S in SEEDS:
                Q = pd.DataFrame([json.loads(l) for l in open(f"data/splits/coco2017_seed{S}/{sp}.jsonl")]).set_index("qid")
                Q["yes"] = Q.answer == "Yes"
                cols = [m for m, L_ in METH.items() if os.path.exists(path(S, tag, sp, L_))]
                for m in cols:
                    v = pd.read_csv(path(S, tag, sp, METH[m])).drop_duplicates("qid").set_index("qid")["m"].astype(float)
                    assert Q.index.isin(v.index).all(), (tag, sp, S, m)
                    Q[m] = v.reindex(Q.index)
                for fam in ("forall", "exists"):
                    d = Q[Q.qtype.str.startswith(fam)].reset_index()
                    PT[(S, fam)], BB[(S, fam)] = boot(fam, d, cols, NB, rng)
            for fam, fn in (("forall", "All"), ("exists", "Any")):
                for m in METH:
                    have = [S for S in SEEDS if m in PT[(S, fam)]]
                    if not have:
                        continue
                    bm = np.mean([BB[(S, fam)][m] for S in have], axis=0)
                    rows.append(dict(model=name, set=spn, q=fn, method=m, seeds="·".join(map(str, have)),
                                     auc=float(np.mean([PT[(S, fam)][m] for S in have])), lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5),
                                     **{f"s{S}": PT[(S, fam)].get(m, np.nan) for S in SEEDS}))
                for a_, b_ in (("M1-Min", "M2-Min"), ("CE SFT", "M2-Min"), ("M1-Min", "CE SFT"), ("M2-Min", "M2-Mean"), ("M1-Min", "Vanilla"),
                               ("CE SFT", "Vanilla"), ("M1-Min", "M1-Mean"), ("M1-Mean", "M2-Min"), ("M1-Mean", "M2-Mean"), ("M1-Mean", "Vanilla")):
                    have = [S for S in SEEDS if a_ in PT[(S, fam)] and b_ in PT[(S, fam)]]
                    for grp in [[S] for S in have] + ([have] if len(have) > 1 else []):
                        dd = np.mean([BB[(S, fam)][a_] - BB[(S, fam)][b_] for S in grp], axis=0)
                        drows.append(dict(model=name, set=spn, q=fn, a=a_, b=b_, seeds="·".join(map(str, grp)),
                                          d=float(np.mean([PT[(S, fam)][a_] - PT[(S, fam)][b_] for S in grp])),
                                          lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5)))
        print(name, "done", file=sys.stderr)
    T, Df = pd.DataFrame(rows), pd.DataFrame(drows)
    T.to_csv(f"{out}/table5_auc.csv", index=False)
    Df.to_csv(f"{out}/table5_diff.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    say("######## 표 5: test 의 All AUROC (있는 분할의 평균. 괄호 안은 분할 1 / 2 / 3)")
    t = T[(T.set == "test") & (T.q == "All")]
    say(t.pivot(index="method", columns="model", values="auc").reindex(list(METH))[list(STU_MODELS.values())].round(3).to_string())
    say(t[["model", "method", "seeds", "auc", "lo", "hi", "s1", "s2", "s3"]].round(3).to_string(index=False))
    say("\n######## 짝지은 차이 (a − b), All AUROC. 분할이 여럿이면 분할마다 낸 차이의 평균")
    say(Df[Df.q == "All"].round(3).to_string(index=False))
    say("\n######## Any AUROC (test): 학생 − Vanilla")
    say(Df[(Df.q == "Any") & (Df.b == "Vanilla")].round(3).to_string(index=False))
    full = all(((T.method == m) & (T.set == "test") & (T.q == "All") & (T.seeds == "1·2·3")).sum() == 3 for m in ("M1-Min", "CE SFT"))
    if not full:
        say("\n(M1-Min 학생과 CE SFT 의 분할 2·3 결과가 다 있지 않아 P241–P245 는 판정하지 않는다)")
    else:
        q = lambda st, fam, a_, b_, sd: Df[(Df.set == st) & (Df.q == fam) & (Df.a == a_) & (Df.b == b_) & Df.seeds.isin(sd)]  # noqa: E731
        x = pd.concat([q("test", "All", a_, "M2-Min", ["2", "3"]) for a_ in ("M1-Min", "CE SFT")])
        say(f"\nP241 test All: 학생 − M2-Min 의 CI 하한 > 0 (분할 2·3): {int((x.lo > 0).sum())}/12 -> {'맞음' if (x.lo > 0).all() and len(x) == 12 else '틀림'}")
        x = q("test", "All", "M1-Min", "CE SFT", ["1·2·3"]).set_index("model")
        two = x.loc[[STU_MODELS["qwen7b"], STU_MODELS["internvl8b"]]]
        say(f"P242 7B·InternVL3 의 |M1-Min − CE SFT| ≤ .015 (분할 3개 평균): {int((two.d.abs() <= 0.015).sum())}/2 -> {'맞음' if (two.d.abs() <= 0.015).all() else '틀림'}")
        say(f"P243 3B 의 M1-Min − CE SFT CI 상한 < 0: {x.loc[STU_MODELS['qwen3b']].hi:+.3f} -> {'맞음' if x.loc[STU_MODELS['qwen3b']].hi < 0 else '틀림'}")
        x = pd.concat([q("test", "Any", a_, "Vanilla", ["2", "3"]) for a_ in ("M1-Min", "CE SFT")])
        say(f"P244 test Any: 학생 ≥ Vanilla − .01 (분할 2·3): {int((x.d >= -0.01).sum())}/12 -> {'맞음' if (x.d >= -0.01).all() and len(x) == 12 else '틀림'}")
        x = pd.concat([q(st, "All", a_, "M2-Min", ["2", "3"]) for st in ("큰 N", "처음 보는 클래스") for a_ in ("M1-Min", "CE SFT")])
        say(f"P245 큰 N·처음 보는 클래스 All: 학생 − M2-Min 의 CI 하한 > 0 (분할 2·3): {int((x.lo > 0).sum())}/24 -> {'맞음' if (x.lo > 0).sum() >= 22 else '틀림'} (기준 22칸 이상)")
    # 10절: M1-Mean 을 3개 모델·분할 3개로 넓힌 보충 실행 (P246–P251). 이미 본 7B 분할 1 은 새 칸에서 뺀다
    say("\n######## M1-Mean (10절): 짝지은 차이, test All AUROC")
    say(Df[(Df.q == "All") & (Df.set == "test") & ((Df.a == "M1-Mean") | (Df.b == "M1-Mean"))].round(3).to_string(index=False))
    full2 = ((T.method == "M1-Mean") & (T.set == "test") & (T.q == "All") & (T.seeds == "1·2·3")).sum() == 3
    if not full2:
        say("\n(M1-Mean 의 결과가 3개 모델·분할 3개로 다 있지 않아 P246–P251 은 판정하지 않는다)")
    else:
        new = lambda x: x[x.seeds.isin(["1", "2", "3"]) & ~((x.model == STU_MODELS["qwen7b"]) & (x.seeds == "1"))]  # noqa: E731
        q2 = lambda st, fam, a_, b_: Df[(Df.set == st) & (Df.q == fam) & (Df.a == a_) & (Df.b == b_)]  # noqa: E731
        x = new(q2("test", "All", "M1-Min", "M1-Mean"))
        say(f"\nP246 test All: M1-Min − M1-Mean 의 CI 하한 > 0 (새 8칸): {int((x.lo > 0).sum())}/{len(x)} -> {'맞음' if (x.lo > 0).all() and len(x) == 8 else '틀림'}")
        x = new(q2("test", "All", "M1-Mean", "M2-Min"))
        say(f"P247 test All: M1-Mean − M2-Min 의 CI 상한 < 0 (새 8칸): {int((x.hi < 0).sum())}/{len(x)} -> {'맞음' if (x.hi < 0).all() and len(x) == 8 else '틀림'}")
        x = new(q2("test", "All", "M1-Mean", "Vanilla"))
        say(f"P248 test All: M1-Mean − Vanilla 의 CI 하한 > 0 (새 8칸): {int((x.lo > 0).sum())}/{len(x)} -> {'맞음' if (x.lo > 0).all() and len(x) == 8 else '틀림'}")
        x = q2("test", "All", "M1-Mean", "M2-Mean"); x = x[x.seeds == "1·2·3"]
        say(f"P249 test All: M1-Mean − M2-Mean ≥ −.01 (분할 3개 평균, 3개 모델): {int((x.d >= -0.01).sum())}/{len(x)} -> {'맞음' if (x.d >= -0.01).all() and len(x) == 3 else '틀림'}"
            f" (값 {', '.join(f'{v:+.3f}' for v in x.d)})")
        x = new(q2("test", "Any", "M1-Mean", "Vanilla"))
        say(f"P250 test Any: M1-Mean ≥ Vanilla − .01 (새 8칸): {int((x.d >= -0.01).sum())}/{len(x)} -> {'맞음' if (x.d >= -0.01).all() and len(x) == 8 else '틀림'}")
        x = pd.concat([new(q2(st, "All", "M1-Min", "M1-Mean")) for st in ("큰 N", "처음 보는 클래스")])
        if len(x) < 16:
            say(f"P251 큰 N·처음 보는 클래스 All: 결과가 {len(x)}/16칸뿐이라 판정하지 않는다")
        else:
            say(f"P251 큰 N·처음 보는 클래스 All: M1-Min − M1-Mean 의 CI 하한 > 0 (새 16칸): {int((x.lo > 0).sum())}/16 -> {'맞음' if (x.lo > 0).sum() >= 15 else '틀림'} (기준 15칸 이상)")
    open(f"{out}/table5_report.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    cmd, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    {"strength": strength, "position": position, "rules": rules, "students": students, "aux": aux, "extn": extn, "table5": table5}[cmd](out)
