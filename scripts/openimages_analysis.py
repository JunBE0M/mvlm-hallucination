"""Open Images V7 외부 재현의 분석과 판정 (docs/openimages_check.md 6–8절과 개정 절: 기준 R1–R3, 예측 P106–P115). CPU, 레포 루트에서:

    python scripts/openimages_analysis.py [--raw results/openimages/raw] [--nb 2000]
    python scripts/openimages_analysis.py --simulate <폴더>     # 모의 결과를 만들어 판정 로직만 확인 (실제 결과가 아니다)

입력 (파일 이름 규칙)
  문항   data/openimages/oi_s{S}_main.jsonl (+ oi_s{S}_extreme.jsonl, 돌린 경우)
  바닐라 <raw>/oi_s{S}_main_e1_{tag}.csv, 점검용 <raw>/oi_s{S}_extreme_e1_{tag}.csv
  학생   <raw>/oi_s{S}_main_B_{tag}_{체크포인트}.csv
  단일   <raw>/oi_s{S}_m1_single_{tag}.csv (src.per_image)
지표의 정의는 COCO 쪽과 같은 함수를 쓴다 (scripts/polarity_analysis.py 의 analyze·pattern, scripts/polarity_subset.py 의 사진별 분해 비교).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from polarity_analysis import NS, analyze, gamma, paired_auc_diff, pattern  # noqa: E402
from polarity_subset import MAINF, add_m1, by_cell, gamma_diff, single_stats  # noqa: E402
from src.bench_mih import auc  # noqa: E402
from src.data import read_jsonl  # noqa: E402

NAMES = {"qwen7b": "Qwen2.5-VL-7B", "internvl8b": "InternVL3-8B", "gemma4": "Gemma 4 12B", "both": "b (M2-Min 학생)", "both_m2mean": "M2-Mean 학생"}
COCO12 = {"qwen7b": dict(fpr=.001, fnr=.129, any8=.968, none8=.961, g_all=1.01, m1drop=.012),
          "internvl8b": dict(fpr=.015, fnr=.036, any8=.975, none8=.969, g_all=1.27, m1drop=.008),
          "gemma4": dict(fpr=.012, fnr=.109, any8=.962, none8=.956, g_all=0.92, m1drop=.020)}     # docs/openimages_check.md 4절
COCO12_B_MINUS_MEAN = .103


def rd(p) -> pd.Series:
    return pd.read_csv(p).drop_duplicates("qid").set_index("qid")["m"].astype(float)


def load(S: int, tag: str, student: str | None, raw: str, qdir: str) -> pd.DataFrame | None:
    p = f"{raw}/oi_s{S}_main_B_{tag}_{student}.csv" if student else f"{raw}/oi_s{S}_main_e1_{tag}.csv"
    if not os.path.exists(p):
        return None
    Q = pd.DataFrame(read_jsonl(f"{qdir}/oi_s{S}_main.jsonl"))
    m = rd(p)
    if (~Q.qid.isin(m.index)).any():
        raise ValueError(f"{p}: 결과에 없는 문항 {int((~Q.qid.isin(m.index)).sum())}개")
    parts = [Q.assign(m=m.loc[Q.qid].to_numpy())]
    pe = f"{raw}/oi_s{S}_extreme_e1_{tag}.csv"
    if not student and os.path.exists(pe):
        E = pd.DataFrame(read_jsonl(f"{qdir}/oi_s{S}_extreme.jsonl"))
        parts.append(E.assign(m=rd(pe).loc[E.qid].to_numpy()))
    D = pd.concat(parts, ignore_index=True)
    D["yes"] = D.answer == "Yes"
    D["seed"] = S
    return D


def pair_deltas(D: pd.DataFrame, qf: str) -> dict[int, np.ndarray]:
    c = D[(D.qform == qf) & (D.role == "main")]
    P = c.pivot_table(index=["seed", "pol_pair", "N"], columns="yes", values="m").dropna()
    dl = (P[True] - P[False]).reset_index(name="delta")
    return {n: dl[dl.N == n].delta.to_numpy() for n in NS}


def gamma_gap(D: pd.DataFrame, qa: str, qb: str, nb: int, rng) -> tuple[float, float, float]:
    """γ(qa) − γ(qb). 두 칸은 서로 다른 최소 쌍이라 따로 다시 뽑는다."""
    A, B = pair_deltas(D, qa), pair_deltas(D, qb)
    pt = gamma(A) - gamma(B)
    bs = np.array([gamma({n: rng.choice(v, len(v)) for n, v in A.items()}) - gamma({n: rng.choice(v, len(v)) for n, v in B.items()}) for _ in range(nb)])
    bs = bs[~np.isnan(bs)]
    return (pt, *np.percentile(bs, [2.5, 97.5])) if len(bs) > 0.9 * nb and not np.isnan(pt) else (pt, np.nan, np.nan)


def gamma_class_ci(D: pd.DataFrame, qf: str, nb: int, rng) -> tuple[float, float]:
    """클래스 단위 재추출 (같은 사진의 재사용은 클래스 안에서만 일어난다)."""
    c = D[(D.qform == qf) & (D.role == "main")]
    P = c.pivot_table(index=["seed", "pol_pair", "N", "cls"], columns="yes", values="m").dropna()
    dl = (P[True] - P[False]).reset_index(name="delta")
    classes = sorted(dl.cls.unique())
    by = {(cl, n): dl[(dl.cls == cl) & (dl.N == n)].delta.to_numpy() for cl in classes for n in NS}
    bs = []
    for _ in range(nb):
        pick = rng.choice(classes, len(classes))
        bs.append(gamma({n: np.concatenate([by[(cl, n)] for cl in pick]) for n in NS}))
    bs = np.array(bs)
    bs = bs[~np.isnan(bs)]
    return tuple(np.percentile(bs, [2.5, 97.5])) if len(bs) > 0.9 * nb else (np.nan, np.nan)


def a2_outcome(v_drop: float, m_drop: float) -> str:
    """docs/openimages_check.md 개정 절의 표. 안정 = AUC 하락 (N=2 − N=8) < .05, 하락 = ≥ .08."""
    if v_drop < .08:
        return "두 조건 모두 안정 (희석이 재현되지 않음)" if m_drop < .05 else "바닐라는 안정"
    if m_drop < .05:
        return "사진별 분해는 안정, 바닐라만 하락 (집계 실패를 강하게 지지)"
    return "둘 다 하락, 바닐라가 더 큼 (인식과 집계가 함께)" if v_drop - m_drop >= .05 else "하락폭이 비슷함 (집계 실패의 독립 근거 부족)"


def best_threshold(score, yes) -> float:
    """val 에서 균형 정확도가 최대인 임계값 (pred = score > t). scripts/calibrate.py 와 같은 규칙."""
    score, yes = np.asarray(score, float), np.asarray(yes, bool)
    s = np.unique(score)
    cands = np.concatenate([[s[0] - 1.0], (s[:-1] + s[1:]) / 2, [s[-1] + 1.0]])
    pos, neg = np.sort(score[yes]), np.sort(score[~yes])
    ba = ((1 - np.searchsorted(pos, cands, side="right") / len(pos)) + np.searchsorted(neg, cands, side="right") / len(neg)) / 2
    best = ba.max()
    i = int(np.flatnonzero(np.isclose(ba, best, rtol=0, atol=1e-12))[0])
    j = i
    while j + 1 < len(ba) and np.isclose(ba[j + 1], best, rtol=0, atol=1e-12):
        j += 1
    return float((cands[i] + cands[j]) / 2)


def threshold_transfer(a, data: dict, stu: dict, say) -> None:
    """COCO val (seed 1) 에서 고른 임계값을 Open Images 의 All·Any 에 적용. Open Images 에서 임계값을 고르지 않는다."""
    say("\n######## 임계값 전이 (보조): COCO val seed 1 에서 균형 정확도로 고른 임계값을 All·Any 에 적용. None·NotAll 은 val 문항이 없어 임계값 0 만.")
    subjects = [(t, None, data[t]) for t in data] + [("qwen7b", ck, d) for ck, d in stu.items()]
    rows = []
    for tag, ck, D in subjects:
        p = f"{a.base_raw}/b/coco2017_s1_B_e1_val_{tag}_{ck}.csv" if ck else f"{a.base_raw}/vanilla/coco2017_s1_e1_val_{tag}.csv"
        name = NAMES.get(ck, ck) if ck else NAMES.get(tag, tag)
        if not os.path.exists(p):
            say(f"{name}: COCO val 결과가 없어 판정 불가 (임계값 0 만 보고)")
            continue
        V = pd.read_csv(p).drop_duplicates("qid")
        for fam, qf, lab in (("forall", "all", "All"), ("exists", "any", "Any")):
            v = V[V.qtype.str.startswith(fam)]
            t = best_threshold(v.m, v.answer == "Yes")
            c = D[(D.qform == qf) & (D.role == "main")]
            for thr, tl in ((0.0, "임계값 0"), (t, f"val 임계값 {t:+.2f}")):
                pred = c.m > thr
                rows.append({"대상": name, "질문": lab, "임계값": tl, "COCO val 정확도": round(float(((v.m > thr) == (v.answer == "Yes")).mean()), 3),
                             "Open Images 정확도": round(float((pred == c.yes).mean()), 3), "거짓 양성률": round(float(pred[~c.yes].mean()), 3),
                             "거짓 음성률": round(float((~pred[c.yes]).mean()), 3), "Yes 비율": round(float(pred.mean()), 3)})
    if rows:
        say(pd.DataFrame(rows).to_string(index=False))


def analyze_all(a, say) -> None:
    rng = np.random.default_rng(0)
    ok = lambda b: "성공" if b else "실패"  # noqa: E731
    res, data, crit, stats, tabs, gds = {}, {}, {}, {}, {}, {}
    for tag in a.models:
        parts = [load(S, tag, None, a.raw, a.qdir) for S in a.seeds]
        if any(p is None for p in parts):
            say(f"[{tag}] 결과 파일 없음 -> 건너뜀")
            continue
        D = pd.concat(parts, ignore_index=True)
        singles = pd.concat([pd.read_csv(f"{a.raw}/oi_s{S}_m1_single_{tag}.csv").drop_duplicates("key").set_index("key") for S in a.seeds])
        singles = singles[~singles.index.duplicated()]
        R, _ = analyze(D, singles["m"], a.nb, rng)
        M = add_m1(D, singles["m"])
        T = pd.concat({"바닐라": by_cell(M, "m"), "사진별 분해 (규칙에 맞게)": by_cell(M, "m1_rule"), "사진별 분해 (평균)": by_cell(M, "m1_mean")})
        gd = gamma_diff(M, "m", "m1_rule", a.nb, rng)
        used = {f"{c.replace(' ', '_')}|{i}" for c, ids in zip(D.cls, D.image_ids) for i in ids}
        st = single_stats(singles, used)
        res[tag], data[tag], stats[tag], tabs[tag], gds[tag] = R, D, st, T, gd
        say(f"\n######## {NAMES.get(tag, tag)} (seed {a.seeds}, 본 칸 문항 {int((D.role == 'main').sum()):,})")
        say(R.loc[list(MAINF), ["칸", "auc", "auc_N2", "auc_N8", "gamma", "gamma_lo", "gamma_hi", "판정", "극단대조_auc", "beta_norm", "acc0", "yes_ratio"]].round(3).to_string())
        fr = []
        for qf in MAINF:
            c = D[(D.qform == qf) & (D.role == "main")]
            fr.append({"칸": qf, "거짓 양성률 (정답 No 에 Yes)": round(float((c.m[~c.yes] > 0).mean()), 3), "거짓 음성률 (정답 Yes 에 No)": round(float((c.m[c.yes] <= 0).mean()), 3)})
        say(pd.DataFrame(fr).to_string(index=False))
        say(f"패턴 (기존 규칙): {pattern(R)}")
        if R.극단대조_auc.notna().any():
            low = [f"{R.loc[q, '칸']} {R.loc[q, '극단대조_auc']:.3f}" for q in MAINF if R.loc[q, "극단대조_auc"] < .95]
            say("문장 이해 점검 (모두 있음 대 모두 없음의 AUC ≥ .95): " + ("네 칸 모두 통과" if not low else "미달 -> " + ", ".join(low) + " (그 칸은 판정에서 빼고 따로 표시한다)"))
        else:
            say("문장 이해 점검: 점검용 문항 결과 없음")
        say(f"단일 사진 ({st['n']:,}개): AUC {st['auc']:.4f}, 정확도 {st['acc']:.3f}, 거짓 양성률 {st['fpr']:.3f}, 거짓 음성률 {st['fnr']:.3f}, 점수 차 {st['margin']:.2f}"
            + ("" if st["auc"] >= .96 else "  [판독 전제 미달: 단일 사진 AUC < .96]"))
        say(T[["auc", "auc_N2", "auc_N8", "drop", "gamma"]].round(3).to_string())
        say("γ(바닐라) − γ(규칙에 맞는 사진별 분해) [95% CI]: " + ", ".join(f"{q} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" for q, v in gd.items()))
        g1 = gamma_gap(D, "all", "any", a.nb, rng)
        g2 = gamma_gap(D, "notall_a", "none_a", a.nb, rng)
        gap8 = min(R.loc["any", "auc_N8"], R.loc["none_a", "auc_N8"]) - max(R.loc["all", "auc_N8"], R.loc["notall_a", "auc_N8"])
        vd, md = T.loc[("바닐라", "all"), "drop"], T.loc[("사진별 분해 (규칙에 맞게)", "all"), "drop"]
        r1 = bool(R.loc["all", "판정"] == "희석 있음")
        r2 = bool(gap8 >= .05 and g1[1] > 0 and g2[1] > 0)
        r3 = bool(gd["all"][1] > 0 and vd - md >= .05)
        crit[tag] = dict(R1=r1, R2=r2, R3=r3, gap8=gap8, g1=g1, g2=g2, vd=vd, md=md)
        say(f"R1 희석: {ok(r1)} | R2 극성 비대칭: {ok(r2)} (N=8 차이 {gap8:+.3f}, γ_All − γ_Any {g1[0]:+.2f} [{g1[1]:+.2f}, {g1[2]:+.2f}], "
            f"γ_NotAll − γ_None {g2[0]:+.2f} [{g2[1]:+.2f}, {g2[2]:+.2f}]) | R3 판독이 아니라 집계: {ok(r3)} (AUC 하락 바닐라 {vd:.3f} 대 사진별 분해 {md:.3f})")
        say(f"사진별 분해와의 비교 (All): {a2_outcome(vd, md)} -> 모델 판정: {['재현되지 않음', '재현되지 않음', '부분 재현', '재현'][r1 + r2 + r3]}")
        lo, hi = gamma_class_ci(D, "all", a.nb, rng)
        per = {S: gamma(pair_deltas(D[D.seed == S], "all")) for S in a.seeds}
        say(f"의존성 확인 (All 의 γ): 클래스 단위 재추출 CI [{lo:.2f}, {hi:.2f}] (쌍 재추출 [{R.loc['all', 'gamma_lo']:.2f}, {R.loc['all', 'gamma_hi']:.2f}]), "
            f"seed 별 {', '.join(f'{S}: {v:.2f}' for S, v in per.items())}" + ("" if lo > 0.5 or not r1 else "  [R1 은 쌍 재추출에서만 성립]"))
    done = [t for t in a.models if t in res]
    if len(done) < len(a.models):
        say("\n모델이 모자라 예측 판정을 하지 않는다.")
        return
    n = len(done)
    say(f"\n######## 사전 예측 판정 (바닐라 {n}개)")
    k1 = sum(stats[t]["auc"] >= .96 for t in done)
    k2 = sum(stats[t]["fpr"] > COCO12[t]["fpr"] for t in done)
    k3 = sum(stats[t]["fnr"] < COCO12[t]["fnr"] for t in done)
    say(f"P106 단일 사진 AUC ≥ .96: {k1}/{n} (기준 {n}), 거짓 양성률 > COCO: {k2}/{n} (기준 {n}), 거짓 음성률 < COCO: {k3}/{n} (기준 2) ->", ok(k1 == n and k2 == n and k3 >= 2))
    k = sum(res[t].loc["all", "판정"] == "희석 있음" for t in done)
    say(f"P107 All 이 '희석 있음': {k}/{n} (기준 2) ->", ok(k >= 2))
    k = sum(res[t].loc["notall_a", "판정"] == "희석 있음" for t in done)
    say(f"P108 NotAll 이 '희석 있음': {k}/{n} (기준 2) ->", ok(k >= 2))
    ka = sum(res[t].loc["any", "판정"] == "희석 없음" for t in done)
    kn = sum(res[t].loc["none_a", "판정"] == "희석 없음" for t in done)
    kl = sum(res[t].loc["any", "auc_N8"] < COCO12[t]["any8"] and res[t].loc["none_a", "auc_N8"] < COCO12[t]["none8"] for t in done)
    say(f"P109 Any '희석 없음' {ka}/{n}, None '희석 없음' {kn}/{n} (각 기준 2), Any·None 의 N=8 AUC 가 COCO 보다 낮음 {kl}/{n} (기준 2) ->", ok(ka >= 2 and kn >= 2 and kl >= 2))
    kg = sum(crit[t]["gap8"] >= .05 for t in done)
    kp = sum(crit[t]["g1"][0] > 0 and crit[t]["g2"][0] > 0 for t in done)
    kc = sum(crit[t]["g1"][1] > 0 and crit[t]["g2"][1] > 0 for t in done)
    say(f"P110 N=8 차이 ≥ .05: {kg}/{n} (기준 {n}), γ 순서 (점추정) {kp}/{n} (기준 {n}), 두 차이의 CI 하한 > 0: {kc}/{n} (기준 2) ->", ok(kg == n and kp == n and kc >= 2))
    k1 = sum(gds[t]["all"][1] > 0 for t in done)
    k2 = sum(crit[t]["vd"] - crit[t]["md"] >= .05 for t in done)
    k3 = sum(crit[t]["md"] > COCO12[t]["m1drop"] for t in done)
    say(f"P111 γ 차이의 CI 하한 > 0 (All): {k1}/{n} (기준 {n}), 하락폭 차이 ≥ .05: {k2}/{n} (기준 2), 사진별 분해의 하락폭 > COCO: {k3}/{n} (기준 2) ->", ok(k1 == n and k2 >= 2 and k3 >= 2))
    k1 = sum(res[t].loc["all", "beta_norm"] < 1 for t in done)
    k2 = sum(res[t].loc["any", "beta_norm"] < -1 for t in done)
    say(f"P112 All 의 정규화 β < +1: {k1}/{n}, Any 의 정규화 β < −1: {k2}/{n} (각 기준 {n}) ->", ok(k1 == n and k2 == n))
    verdicts = {t: sum(crit[t][r] for r in ("R1", "R2", "R3")) for t in done}
    full = sum(v == 3 for v in verdicts.values())
    overall = "재현됨" if full >= 2 else ("부분 재현" if full == 1 else "재현되지 않음")
    say(f"P114 전체 판정: R1–R3 을 모두 충족한 모델 {full}/{n} -> {overall} ->", ok(full >= 2))
    k = sum(abs(res[t].loc["all", "gamma"] - COCO12[t]["g_all"]) <= .4 for t in done)
    p115a = k >= 2

    # 학생 (7B)
    stu = {}
    for ck in a.students:
        parts = [load(S, "qwen7b", ck, a.raw, a.qdir) for S in a.seeds]
        if all(p is not None for p in parts):
            stu[ck] = pd.concat(parts, ignore_index=True)
    if {"both", "both_m2mean"} <= set(stu) and "qwen7b" in data:
        V = data["qwen7b"]
        V = V[V.role == "main"]
        say("\n######## 기존 학생의 전이 (Qwen2.5-VL-7B, 학습 seed 1 의 체크포인트)")
        for ck, d in stu.items():
            c = d[d.role == "main"]
            say(f"{NAMES[ck]}: " + ", ".join(f"{qf} AUC {np.mean([auc(g.m, g.yes) for _, g in c[c.qform == qf].groupby('seed')]):.3f} (γ {gamma(pair_deltas(d, qf)):.2f})" for qf in MAINF))
        d1 = paired_auc_diff(stu["both"], stu["both_m2mean"], "all", a.nb, rng)
        d2 = paired_auc_diff(stu["both"], V, "all", a.nb, rng)
        d3 = paired_auc_diff(stu["both"], V, "notall_a", a.nb, rng)
        d4 = paired_auc_diff(stu["both_m2mean"], V, "all", a.nb, rng)
        gb, gm = gamma(pair_deltas(stu["both"], "all")), gamma(pair_deltas(stu["both_m2mean"], "all"))
        f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"  # noqa: E731
        say(f"All AUC: b − M2-Mean {f(d1)}, b − 바닐라 {f(d2)}, M2-Mean − 바닐라 {f(d4)} | NotAll AUC: b − 바닐라 {f(d3)} | All 의 γ: b {gb:.2f}, M2-Mean {gm:.2f}")
        say("P113 b − M2-Mean 의 CI 하한 > 0, γ(b) < γ(M2-Mean), b − 바닐라의 CI 하한 > 0 (All·NotAll), M2-Mean − 바닐라 ≤ +.06 ->",
            ok(d1[1] > 0 and gb < gm and d2[1] > 0 and d3[1] > 0 and d4[0] <= .06))
        say(f"P115 All 의 γ 가 COCO 와 0.4 이내: {k}/{n} (기준 2), b − M2-Mean ({d1[0]:+.3f}) < COCO 의 {COCO12_B_MINUS_MEAN:+.3f} ->", ok(p115a and d1[0] < COCO12_B_MINUS_MEAN))
    else:
        say(f"\nP113·P115: 학생 결과가 없어 판정 불가. P115 앞부분 (γ 가 COCO 와 0.4 이내) {k}/{n}")
    threshold_transfer(a, data, stu, say)


def simulate(folder: str, qdir: str, seeds, rng) -> None:
    """판정 로직 확인용 모의 결과. 사진별 증거 s 를 만들고, 바닐라는 All·NotAll 에 평균, Any·None 에 max 를 쓰는 모델로 흉내 낸다."""
    os.makedirs(folder, exist_ok=True)
    for tag, noise in (("qwen7b", 1.0), ("internvl8b", 1.2), ("gemma4", 0.8)):
        for S in seeds:
            for which in ("main", "extreme"):
                Q = read_jsonl(f"{qdir}/oi_s{S}_{which}.jsonl")
                ev, rows = {}, []
                for q in Q:
                    s = []
                    for k, i in enumerate(q["image_ids"]):
                        key = f"{q['cls'].replace(' ', '_')}|{i}"
                        if key not in ev:
                            r = np.random.default_rng(abs(hash((tag, key))) % 2 ** 32)
                            ev[key] = (r.normal(6, 3) if k in q["present_positions"] else r.normal(-6, 4), int(k in q["present_positions"]))
                        s.append(ev[key][0])
                    s = np.array(s)
                    base = s.mean() if q["family"] in ("forall", "notall") else s.max()
                    m = (base if q["family"] in ("forall", "exists") else -base) + rng.normal(0, noise)
                    rows.append(dict(qid=q["qid"], m=m))
                pd.DataFrame(rows).to_csv(f"{folder}/oi_s{S}_{which}_e1_{tag}.csv", index=False)
                if which == "main":
                    pd.DataFrame([dict(key=k, m=v[0], present=v[1]) for k, v in ev.items()]).to_csv(f"{folder}/oi_s{S}_m1_single_{tag}.csv", index=False)
                    if tag == "qwen7b":
                        for ck, w in (("both", 0.8), ("both_m2mean", 0.1)):
                            out = []
                            for q in Q:
                                s = np.array([ev[f"{q['cls'].replace(' ', '_')}|{i}"][0] for i in q["image_ids"]])
                                agg = (w * s.min() + (1 - w) * s.mean()) if q["family"] in ("forall", "notall") else s.max()
                                out.append(dict(qid=q["qid"], m=(agg if q["family"] in ("forall", "exists") else -agg) + rng.normal(0, 1)))
                            pd.DataFrame(out).to_csv(f"{folder}/oi_s{S}_main_B_{tag}_{ck}.csv", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--models", nargs="*", default=["qwen7b", "internvl8b", "gemma4"])
    ap.add_argument("--students", nargs="*", default=["both", "both_m2mean"])
    ap.add_argument("--raw", default="results/openimages/raw")
    ap.add_argument("--qdir", default="data/openimages")
    ap.add_argument("--base_raw", default="results/coco2017_custom/raw")
    ap.add_argument("--out", default=os.environ.get("OUT", "results/openimages/analysis"))
    ap.add_argument("--nb", type=int, default=2000)
    ap.add_argument("--simulate", default=None, help="모의 결과를 이 폴더에 만들고 그것으로 분석한다 (판정 로직 확인용)")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 260)
    L: list[str] = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        L.append(s)

    if a.simulate:
        simulate(a.simulate, a.qdir, a.seeds, np.random.default_rng(1))
        a.raw, a.out = a.simulate, a.simulate
        say("*** 모의 결과다. 실제 모델 출력이 아니다 (판정 로직 확인용) ***")
    os.makedirs(a.out, exist_ok=True)
    analyze_all(a, say)
    Path(a.out, "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
