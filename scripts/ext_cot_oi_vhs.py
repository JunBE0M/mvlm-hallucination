"""자유 형식 CoT·Open Images·Visual Haystacks 의 모델 확장: 분석과 판정 (docs/ext_cot_oi_vhs.md, P269–P282). CPU, 레포 루트에서:

    python scripts/ext_cot_oi_vhs.py gate        # 이미 있는 7B 결과로 재현 관문만 (새 결과를 읽지 않는다)
    python scripts/ext_cot_oi_vhs.py cot         # E1: InternVL3-8B, Qwen3-VL-8B, Gemma 4 12B 의 자유 형식 CoT (P269–P273)
    python scripts/ext_cot_oi_vhs.py oi          # E2: 3B·InternVL3 학생의 Open Images (P274–P279)
    python scripts/ext_cot_oi_vhs.py vhs         # E3: 3B·InternVL3 의 Visual Haystacks (P280–P282)

기존 스크립트는 고치지 않고 함수를 불러 쓴다: scripts/cot_long_analysis.py (자연 완료·정확도·γ), scripts/cot_long_text_check.py (부정 표현),
scripts/openimages_analysis.py (문항 읽기), scripts/polarity_analysis.py (γ·칸 판정·짝지은 AUROC 차이), src/bench_common.py (묶음 재추출).
출력: <out>/{cot,oi,vhs}.txt (기본 results/ext0102/analysis). gate 는 화면에만 찍는다.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cot_long_analysis as CL  # noqa: E402
import openimages_analysis as OA  # noqa: E402
import polarity_analysis as PA  # noqa: E402
from cot_long_text_check import NEG  # noqa: E402
from src import bench_common as BC  # noqa: E402
from src.bench_mih import auc  # noqa: E402
from src.data import read_jsonl  # noqa: E402

NAMES = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "internvl8b": "InternVL3-8B", "qwen3vl8b": "Qwen3-VL-8B", "gemma4": "Gemma 4 12B"}
NS = (2, 4, 6, 8)
MAINF = ("all", "notall_a", "any", "none_a")
CELL = {"all": "All", "notall_a": "NotAll", "any": "Any", "none_a": "None"}
STU = {"both": "min-target", "both_m2mean": "mean-target"}
COCO_MIN_MINUS_MEAN = {"qwen3b": .102, "internvl8b": .089}          # COCO test 분할 1 의 All AUROC 차이 (results_tables.md 18절)
# 줄 대응: 번호 줄 (29-1절의 규칙) 또는 "Image k" / "Picture k" / "Photo k" 로 시작하는 줄 (docs/ext_cot_oi_vhs.md 2-1절에서 더함)
LINE_A = re.compile(r"^\s*(?:\*\*)?(\d+)[\.\)]")
LINE_B = re.compile(r"^\s*(?:[-*•#>]+\s*)*(?:\*\*)?\s*(?:image|picture|photo)\s*#?(\d+)\b", re.I)


def f3(v) -> str:
    return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"


def verdict_word(b) -> str:
    return "판정 불가" if b is None else ("맞음" if b else "틀림")


# ------------------------------------------------------------------ E1: 자유 형식 CoT
def image_lines(text: str) -> dict[int, str]:
    out: dict[int, str] = {}
    for ln in str(text).splitlines():
        m = LINE_A.match(ln) or LINE_B.match(ln)
        if m:
            out.setdefault(int(m.group(1)), ln)          # 같은 번호가 여러 번 나오면 처음 것
    return out


def text_check(Z: pd.DataFrame) -> dict:
    """자연 완료된 정답 No 문항: 없는 사진 줄에 부정 표현을 적었는가, 그런데도 최종 답이 Yes 인가 (N 별)."""
    g = Z[(Z.case == "자연 완료") & ~Z.yes]
    rows = []
    for q, r in g.iterrows():
        L, n = image_lines(r.gen_text), int(r.N)
        absn = json.loads(r.absent_positions) if isinstance(r.absent_positions, str) else list(r.absent_positions)
        full = all(k in L for k in range(1, n + 1))
        rows.append(dict(qid=q, N=n, full=full, neg=bool(full and absn and all(NEG.search(L[p + 1]) for p in absn)), ans=r.gen_answer))
    R = pd.DataFrame(rows)
    out = dict(cover=float(R.full.mean()) if len(R) else float("nan"), n_no=len(R), by_n={})
    for n in NS:
        w = R[(R.N == n) & R.neg] if len(R) else R
        out["by_n"][n] = dict(no=int((R.N == n).sum()) if len(R) else 0, neg=len(w), yes=int((w.ans == "Yes").sum()) if len(w) else 0,
                              rate=float((w.ans == "Yes").mean()) if len(w) else float("nan"))
    out["table"] = R
    return out


def cot_one(tag: str, a, rng, say, long_path: str | None = None) -> dict | None:
    p_long = long_path or f"{a.cot_raw}/cotlong_s1_test_Z_{tag}.csv"
    p_dir = f"{a.base_raw}/vanilla/coco2017_s1_e1_test_{tag}.csv"
    p_m1 = f"{a.base_raw}/m1/coco2017_s1_m1_agg_test_{tag}.csv"
    say(f"\n################ {NAMES.get(tag, tag)}")
    if not os.path.exists(p_long):
        say(f"본 평가 결과 없음 ({p_long}) -> 이 모델은 세지 않는다")
        return None
    Z = CL.load(p_long, "long")
    D = CL.load(p_dir, "D").loc[Z.index]
    say(f"문항 {len(Z)} (All). 생성 상한 {int(Z.max_new_tokens.iloc[0])}, 반복 벌점 {Z.repetition_penalty.iloc[0]}, 종료 사유 {Z.finish_reason.value_counts().to_dict()}, "
        f"생성 토큰 평균 {Z.n_gen_tokens.mean():.0f} (N별 중앙값 { {int(n): int(g.n_gen_tokens.median()) for n, g in Z.groupby('N')} })")
    say(f"비용: 디코딩 걸음 합 {int(Z.n_gen_tokens.sum()):,}, 프롬프트 처리 forward {len(Z)}회 + 점수 읽기 forward {len(Z)}회, "
        f"생성 {Z.sec_gen.sum() / 3600:.2f} GPU시간, 점수 읽기 {Z.sec_read.sum() / 3600:.2f} GPU시간 (토큰당 {Z.sec_gen.sum() / max(Z.n_gen_tokens.sum(), 1):.3f}초)")
    CL.summarize(D, "직접 답 D (logit 기반 판정)", a.nb, rng, say)
    CL.summarize(Z, "자유 형식 CoT (Z)", a.nb, rng, say)
    nat = Z.case == "자연 완료"
    rate, rn = float(nat.mean()), {n: float(nat[Z.N == n].mean()) for n in NS}
    r = dict(tag=tag, n=len(Z), rate=rate, rate_n=rn, complete=len(Z) == 800)
    zn = Z[nat]
    agree = float(((zn.m > 0) == (zn.gen_answer == "Yes")).mean()) if len(zn) else float("nan")
    r["agree"], r["auc_ok"] = agree, bool(agree >= .98)
    say(f"점수 읽기 자리 점검: 자연 완료 {len(zn)}문항에서 logit 판정과 쓴 답의 일치율 {agree:.1%} (기준 98%) -> {'통과' if r['auc_ok'] else '미달: AUROC·γ 는 쓰지 않는다'}")
    r["p269"] = bool(rate >= .95 and rn[8] >= .90)
    say(f"[P269] 자연 완료율 전체 {rate:.1%} (기준 95%), N=8 {rn[8]:.1%} (기준 90%) -> {'충족' if r['p269'] else '미달'}")
    # P270: 자연 완료 문항의 정확도 N=2 − N=8 ≥ .08 (CI 하한 > 0), AUROC 하락 ≥ .05
    z2, z8 = Z[nat & (Z.N == 2)], Z[nat & (Z.N == 8)]
    if rn[2] < .8 or rn[8] < .8:
        r["p270"] = None
        say("[P270] 판정 불가 (N=2 또는 N=8 의 자연 완료율 80% 미만)")
    else:
        a2, a8 = (z2.gen_answer == z2.answer).to_numpy(float), (z8.gen_answer == z8.answer).to_numpy(float)
        bs = np.array([rng.choice(a2, len(a2)).mean() - rng.choice(a8, len(a8)).mean() for _ in range(a.nb)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        d_acc, d_auc = a2.mean() - a8.mean(), auc(z2.m, z2.yes) - auc(z8.m, z8.yes)
        acc_ok = bool(d_acc >= .08 and lo > 0)
        r["p270"] = bool(acc_ok and d_auc >= .05) if r["auc_ok"] else acc_ok
        r.update(acc2=float(a2.mean()), acc8=float(a8.mean()), d_acc=float(d_acc), d_acc_ci=(float(lo), float(hi)), d_auc=float(d_auc), auc8=float(auc(z8.m, z8.yes)))
        say(f"[P270] 자연 완료 문항의 정확도 N=2 {a2.mean():.3f} − N=8 {a8.mean():.3f} = {d_acc:+.3f} [{lo:+.3f}, {hi:+.3f}] (기준 ≥ .08, CI 하한 > 0), "
            f"AUROC 하락 {d_auc:+.3f} (기준 ≥ .05{'' if r['auc_ok'] else '. 점검 미달이라 정확도 기준만 본다'}) -> {'충족' if r['p270'] else '미달'}")
        r["big_drop_gone"] = bool(abs(d_acc) <= .05 and r["auc_ok"] and auc(z8.m, z8.yes) >= .93)
        say(f"  희석이 크게 줄었는가 (N=8 정확도가 N=2 와 5%p 이내이고 N=8 의 All AUROC ≥ .93): {'예' if r['big_drop_gone'] else '아니오'} (N=8 AUROC {auc(z8.m, z8.yes):.3f})")
    # P271: N=8 자연 완료 문항의 AUROC − 같은 문항의 사진별 분해 기준선 (CI 상한 < −.05)
    if rn[8] < .8 or not r["auc_ok"] or not os.path.exists(p_m1):
        r["p271"] = None
        say("[P271] 판정 불가 (N=8 의 자연 완료율 80% 미만, 점수 읽기 자리 점검 미달, 또는 사진별 분해 결과 없음)")
    else:
        B = pd.read_csv(p_m1).drop_duplicates("qid").set_index("qid").reindex(z8.index)
        zm, bm, y = z8.m.to_numpy(), B.m.to_numpy(float), z8.yes.to_numpy()
        pt = auc(zm, y) - auc(bm, y)
        lo, hi = CL.boot(lambda s: auc(zm[s], y[s]) - auc(bm[s], y[s]) if y[s].min() != y[s].max() else np.nan, len(y), a.nb, rng)
        r["p271"], r["d_m1"] = bool(hi < -.05), (float(pt), lo, hi)
        say(f"[P271] N=8 자연 완료 {len(z8)}문항: CoT AUROC {auc(zm, y):.3f} − 사진별 분해 기준선 {auc(bm, y):.3f} = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] (기준: CI 상한 < −.05) -> {'충족' if r['p271'] else '미달'}")
    # P272: 전체 문항 정확도 Z − D (자연 완료가 아닌 문항은 오답)
    zc, dc = Z.correct.to_numpy(float), D.correct.to_numpy(float)
    lo, hi = CL.boot(lambda s: zc[s].mean() - dc[s].mean(), len(zc), a.nb, rng)
    r["d_zd"] = (float(zc.mean() - dc.mean()), lo, hi)
    r["p272"] = None if rate < .8 else bool(lo > 0)
    say(f"[P272] 전체 문항 정확도 Z {zc.mean():.3f} 대 D {dc.mean():.3f}, 차이 {f3(r['d_zd'])} -> "
        + ("세지 않음 (자연 완료율 80% 미만)" if r["p272"] is None else ("CI 하한 > 0" if r["p272"] else "CI 하한 ≤ 0")))
    say("  N별 전체 문항 정확도 Z / D: " + ", ".join(f"N={n} {Z[Z.N == n].correct.mean():.3f} / {D[D.N == n].correct.mean():.3f}" for n in NS))
    # P273: 없는 사진 줄에 부정 표현을 적은 문항의 최종 Yes 비율, N=8 − N=2 ≥ .10
    T = text_check(Z)
    b2, b8 = T["by_n"][2], T["by_n"][8]
    say(f"[P273] 자연 완료된 정답 No {T['n_no']}문항 가운데 사진마다 줄을 대응시킨 비율 {T['cover']:.1%} (기준 80%). 없는 사진 줄에 부정 표현 / 그중 최종 Yes: "
        + ", ".join(f"N={n} {v['neg']}/{v['no']}, {v['yes']} ({v['rate']:.1%})" if v["neg"] else f"N={n} 0/{v['no']}" for n, v in T["by_n"].items()))
    if not (T["cover"] >= .8) or b2["neg"] < 30 or b8["neg"] < 30:
        r["p273"] = None
        say("  -> 판정 불가 (줄 대응 80% 미만이거나 N=2 또는 N=8 에서 부정 표현을 적은 문항이 30개 미만)")
    else:
        r["p273"] = bool(b8["rate"] - b2["rate"] >= .10)
        say(f"  -> N=8 − N=2 = {b8['rate'] - b2['rate']:+.3f} (기준 ≥ .10): {'충족' if r['p273'] else '미달'}")
    r["text"] = {n: (v["neg"], v["yes"]) for n, v in T["by_n"].items()}
    fy = Z[nat & (Z.N == 8) & ~Z.yes & (Z.gen_answer == "Yes")].sort_index().head(20)
    if getattr(a, "out", None) and len(fy):
        R = T["table"].set_index("qid")
        with open(Path(a.out) / f"cot_N8_false_yes_{tag}.txt", "w", encoding="utf-8") as f:
            f.write(f"{NAMES.get(tag, tag)}: N=8 의 거짓 Yes 가운데 처음 20건 (qid 순). 규칙의 판별 = 없는 사진 줄에 부정 표현이 있는가\n")
            for q, x in fy.iterrows():
                f.write(f"\n===== {q} | 없는 자리 {x.absent_positions} | 규칙: 줄 대응 {bool(R.loc[q, 'full'])}, 부정 표현 {bool(R.loc[q, 'neg'])}\n{x.gen_text}\n")
        say(f"  직접 읽을 N=8 거짓 Yes {len(fy)}건: {a.out}/cot_N8_false_yes_{tag}.txt")
    return r


def cot(a, say) -> None:
    rng = np.random.default_rng(0)
    say("E1 자유 형식 CoT (docs/ext_cot_oi_vhs.md 2절). COCO test 분할 1 의 All 800문항.")
    for tag in a.tags:
        p = f"{a.cot_raw}/cotlong_s1_val_dev_Z1024_{tag}.csv"
        if os.path.exists(p):
            d = pd.read_csv(p).drop_duplicates("qid")
            nat = d.case == "자연 완료"
            say(f"개발 표본 {NAMES.get(tag, tag)}: {len(d)}문항 (상한 1,024), 자연 완료 {nat.mean():.1%}, 512토큰 안 자연 완료 {(nat & (d.n_gen_tokens <= 512)).mean():.1%} "
                f"(N=8 {(nat & (d.n_gen_tokens <= 512))[d.N == 8].mean():.1%}), 가장 긴 글 {int(d.n_gen_tokens.max())}토큰")
    R = {t: cot_one(t, a, rng, say) for t in a.tags}
    done = {t: r for t, r in R.items() if r is not None}
    say("\n################ 사전 예측 판정 (세 모델)")
    for t, r in R.items():
        if r is None:
            say(f"{NAMES.get(t, t)}: 본 평가를 시작하지 못함")
        elif not r["complete"]:
            say(f"{NAMES.get(t, t)}: 문항 {r['n']}/800 (끝나지 않은 결과)")
    say("P269 본 평가를 시작한 모델 모두 자연 완료율 기준 충족: " + ", ".join(f"{NAMES[t]} {'충족' if r['p269'] else '미달'}" for t, r in done.items())
        + " -> " + verdict_word(None if not done else all(r["p269"] for r in done.values())))
    j = {t: r["p270"] for t, r in done.items() if r["p270"] is not None}
    say(f"P270 (주) 희석이 남는다: 판정 가능 {len(j)}개 중 {sum(j.values())}개 충족 (기준 2개 이상) -> " + verdict_word(None if len(j) < 2 else sum(j.values()) >= 2))
    v = [r["p271"] for r in done.values()]
    p271 = False if any(x is False for x in v) else (True if len(v) == 3 and all(x is True for x in v) else None)
    say(f"P271 사진별 분해 기준선에 못 미친다: 충족 {sum(x is True for x in v)}개, 미달 {sum(x is False for x in v)}개, 판정 불가 {3 - sum(x is not None for x in v)}개 (기준 세 모델 모두) -> " + verdict_word(p271))
    j = {t: r["p272"] for t, r in done.items() if r["p272"] is not None}
    say(f"P272 CoT 가 직접 답보다 정확한 모델이 있다: 세는 모델 {len(j)}개 중 CI 하한 > 0 은 {sum(j.values())}개 (기준 1개 이상) -> " + verdict_word(None if not j else sum(j.values()) >= 1))
    j = {t: r["p273"] for t, r in done.items() if r["p273"] is not None}
    say(f"P273 적고도 무시한다: 판정 가능 {len(j)}개 중 {sum(j.values())}개 충족 (기준 2개 이상) -> " + verdict_word(None if len(j) < 2 else sum(j.values()) >= 2))
    gone = [NAMES[t] for t, r in done.items() if r.get("big_drop_gone")]
    say("희석이 크게 준 모델 (2-3절의 표): " + (", ".join(gone) if gone else "없음"))


# ------------------------------------------------------------------ E2: Open Images 의 학생
def oi_cells(D: pd.DataFrame, nb: int, rng) -> pd.DataFrame:
    """칸별 AUROC (seed 별로 내고 평균), N=2·N=8, γ [CI], 칸 판정, 문장 이해 점검 (있으면). scripts/polarity_analysis.py 의 analyze 와 같은 정의."""
    rows = []
    for qf in MAINF:
        c = D[(D.qform == qf) & (D.role == "main")]
        a_all = np.mean([auc(g.m, g.yes) for _, g in c.groupby("seed")])
        a_n = {n: np.mean([auc(g.m, g.yes) for _, g in c[c.N == n].groupby("seed")]) for n in NS}
        g, lo, hi = PA.gamma_ci(PA.pair_delta(c), nb, rng)
        ex = D[(D.qform == qf) & D.comp.isin(["allP", "allN"])] if "comp" in D else D.iloc[:0]
        has_ex = bool((D.role != "main").any()) and len(ex)
        rows.append(dict(qform=qf, 칸=CELL[qf], auc=a_all, auc_N2=a_n[2], auc_N8=a_n[8], gamma=g, gamma_lo=lo, gamma_hi=hi,
                         판정=PA.verdict(lo, hi, a_n[2], a_n[8], g), 점검_auc=np.mean([auc(x.m, x.yes) for _, x in ex.groupby("seed")]) if has_ex else np.nan,
                         yes_ratio=float((c.m > 0).mean())))
    return pd.DataFrame(rows).set_index("qform")


def oi_one(tag: str, a, rng, say) -> dict | None:
    say(f"\n################ {NAMES.get(tag, tag)} (문항 seed {a.seeds}, 학생은 COCO 분할 1 체크포인트)")
    parts = [OA.load(S, tag, None, a.oi_raw, a.oi_qdir) for S in a.seeds]
    stu = {ck: [OA.load(S, tag, ck, a.oi_raw, a.oi_qdir) for S in a.seeds] for ck in STU}
    if any(p is None for p in parts) or any(p is None for ps in stu.values() for p in ps):
        say("결과 파일이 모자람 -> 건너뜀")
        return None
    V = pd.concat(parts, ignore_index=True)
    S = {ck: pd.concat(ps, ignore_index=True) for ck, ps in stu.items()}
    T = {"바닐라": oi_cells(V, a.nb, rng), **{STU[ck]: oi_cells(d, a.nb, rng) for ck, d in S.items()}}
    for name, t in T.items():
        say(f"--- {name}")
        say(t[["칸", "auc", "auc_N2", "auc_N8", "gamma", "gamma_lo", "gamma_hi", "판정", "점검_auc", "yes_ratio"]].round(3).to_string())
    if T["바닐라"].점검_auc.notna().any():
        low = [f"{CELL[q]} {T['바닐라'].loc[q, '점검_auc']:.3f}" for q in MAINF if T["바닐라"].loc[q, "점검_auc"] < .95]
        say("문장 이해 점검 (모두 있음 대 모두 없음의 AUROC ≥ .95): " + ("네 칸 모두 통과" if not low else "미달 -> " + ", ".join(low)))
    Vm = V[V.role == "main"]
    d = dict(min_mean_all=PA.paired_auc_diff(S["both"], S["both_m2mean"], "all", a.nb, rng), min_van_all=PA.paired_auc_diff(S["both"], Vm, "all", a.nb, rng),
             mean_van_all=PA.paired_auc_diff(S["both_m2mean"], Vm, "all", a.nb, rng), min_van_notall=PA.paired_auc_diff(S["both"], Vm, "notall_a", a.nb, rng),
             mean_van_notall=PA.paired_auc_diff(S["both_m2mean"], Vm, "notall_a", a.nb, rng), min_mean_notall=PA.paired_auc_diff(S["both"], S["both_m2mean"], "notall_a", a.nb, rng))
    say(f"All AUROC 차이: min − mean {f3(d['min_mean_all'])}, min − 바닐라 {f3(d['min_van_all'])}, mean − 바닐라 {f3(d['mean_van_all'])}")
    say(f"NotAll AUROC 차이: min − 바닐라 {f3(d['min_van_notall'])}, mean − 바닐라 {f3(d['mean_van_notall'])}, min − mean {f3(d['min_mean_notall'])}")
    keep = {(STU[ck], qf): float(T[STU[ck]].loc[qf, "auc"] - T["바닐라"].loc[qf, "auc"]) for ck in STU for qf in ("any", "none_a")}
    say("Any·None 의 AUROC(학생) − AUROC(바닐라): " + ", ".join(f"{k[0]} {CELL[k[1]]} {v:+.3f}" for k, v in keep.items()))
    return dict(tag=tag, d=d, keep=keep, T=T)


def oi(a, say) -> None:
    rng = np.random.default_rng(0)
    say("E2 Open Images 의 학생 (docs/ext_cot_oi_vhs.md 3절).")
    R = {t: oi_one(t, a, rng, say) for t in a.tags}
    if any(r is None for r in R.values()) or set(a.tags) != {"qwen3b", "internvl8b"}:
        say("\n두 모델(3B, InternVL3)의 결과가 다 있지 않아 예측을 판정하지 않는다.")
        return
    say("\n################ 사전 예측 판정 (3B, InternVL3)")
    k = [R[t]["d"]["min_van_all"][1] > 0 for t in a.tags]
    say(f"P274 (주) All 에서 min − 바닐라의 CI 하한 > 0: {sum(k)}/2 (기준 2) -> " + verdict_word(all(k)))
    say(f"P275 InternVL3 의 All 에서 min − mean 의 CI 하한 > 0: {f3(R['internvl8b']['d']['min_mean_all'])} -> " + verdict_word(R["internvl8b"]["d"]["min_mean_all"][1] > 0))
    say(f"P276 3B 의 All 에서 min − mean 의 CI 하한 > 0: {f3(R['qwen3b']['d']['min_mean_all'])} -> " + verdict_word(R["qwen3b"]["d"]["min_mean_all"][1] > 0))
    k = [R[t]["d"]["min_van_notall"][1] > 0 for t in a.tags]
    say(f"P277 NotAll 에서 min − 바닐라의 CI 하한 > 0: {sum(k)}/2 (기준 2) -> " + verdict_word(all(k)))
    cells = [v >= -.01 for t in a.tags for v in R[t]["keep"].values()]
    say(f"P278 Any·None 유지 (AUROC(학생) ≥ AUROC(바닐라) − .01): {sum(cells)}/{len(cells)}칸 (기준 8) -> " + verdict_word(len(cells) == 8 and all(cells)))
    k = [R[t]["d"]["min_mean_all"][0] < COCO_MIN_MINUS_MEAN[t] for t in a.tags]
    say("P279 All 의 min − mean 이 COCO test 분할 1 의 값보다 작다: " + ", ".join(f"{NAMES[t]} {R[t]['d']['min_mean_all'][0]:+.3f} 대 {COCO_MIN_MINUS_MEAN[t]:+.3f}" for t in a.tags)
        + f" ({sum(k)}/2, 기준 2) -> " + verdict_word(all(k)))


# ------------------------------------------------------------------ E3: Visual Haystacks
VHS_M = {"바닐라": "바닐라", "min-target": "M2-Min 학생 (b)", "mean-target": "M2-Mean 학생"}


def vhs_one(tag: str, a, say) -> dict | None:
    say(f"\n################ {NAMES.get(tag, tag)}")
    Q = pd.DataFrame(read_jsonl(a.vhs_q)).set_index("qid")
    M = BC.find_methods(a.vhs_raw, tag, "vhs")
    if not set(VHS_M.values()) <= set(M):
        say(f"결과 파일이 모자람 (있는 것: {list(M)}) -> 건너뜀")
        return None
    X = {k: M[v].reindex(Q.index).to_numpy(float) for k, v in VHS_M.items()}
    miss = {k: int(np.isnan(x).sum()) for k, x in X.items()}
    if any(miss.values()):
        say(f"결과에 없는 문항: {miss} -> 건너뜀")
        return None
    y, fam, N = (Q.answer == "Yes").to_numpy(), Q.family.to_numpy(), Q.N.to_numpy()

    def sub(k, i, f, n=None):
        m = (fam[i] == f) & ((N[i] == n) if n else True)
        return auc(X[k][i][m], y[i][m])

    def boot(stat, seed=1):            # logs/run/ext_extra/ext_pred.py 와 같은 묶음 재추출 (기준 물체·대상 물체 쌍, 2,000회)
        res = BC.cluster_resamples(Q.cluster.to_numpy(), a.nb, np.random.default_rng(seed))
        bs = np.array([stat(i) for i in res])
        return (float(stat(np.arange(len(Q)))), *map(float, np.nanpercentile(bs, [2.5, 97.5])))

    every = np.arange(len(Q))
    for f, lab in (("forall", "All"), ("exists", "Any")):
        say(f"--- {lab} AUROC (N = 5 / 10 / 20 / 합침)")
        for k in VHS_M:
            say(f"{k}: " + " / ".join(f"{sub(k, every, f, n):.3f}" for n in (5, 10, 20)) + f" / {sub(k, every, f):.3f}")
    d = {}
    for f in ("forall", "exists"):
        for x, z in (("min-target", "바닐라"), ("mean-target", "바닐라"), ("min-target", "mean-target")):
            d[(f, x, z)] = boot(lambda i, x=x, z=z, f=f: sub(x, i, f) - sub(z, i, f))
        say(f"{'All' if f == 'forall' else 'Any'} AUROC 차이 (N 합침): " + ", ".join(f"{x} − {z} {f3(v)}" for (ff, x, z), v in d.items() if ff == f))
    drop = boot(lambda i: sub("바닐라", i, "forall", 5) - sub("바닐라", i, "forall", 20))
    say(f"바닐라 All AUROC(N=5) − AUROC(N=20): {f3(drop)}")
    return dict(tag=tag, d=d, drop=drop)


def vhs(a, say) -> None:
    say("E3 Visual Haystacks (docs/ext_cot_oi_vhs.md 4절). All 700문항, Any 679문항.")
    R = {t: vhs_one(t, a, say) for t in a.tags}
    if any(r is None for r in R.values()) or set(a.tags) != {"qwen3b", "internvl8b"}:
        say("\n두 모델(3B, InternVL3)의 결과가 다 있지 않아 예측을 판정하지 않는다.")
        return
    say("\n################ 사전 예측 판정 (3B, InternVL3. All 문항)")
    k = [R[t]["drop"][0] >= .03 for t in a.tags]
    say("P280 바닐라의 All AUROC(N=5) − AUROC(N=20) ≥ .03: " + ", ".join(f"{NAMES[t]} {R[t]['drop'][0]:+.3f}" for t in a.tags) + f" ({sum(k)}/2, 기준 2) -> " + verdict_word(all(k)))
    v = [R[t]["d"][("forall", "min-target", "바닐라")] for t in a.tags]
    say("P281 min − 바닐라의 점추정 > 0 (2개 모두), CI 하한 > 0 (1개 이상): " + ", ".join(f"{NAMES[t]} {f3(x)}" for t, x in zip(a.tags, v))
        + " -> " + verdict_word(all(x[0] > 0 for x in v) and any(x[1] > 0 for x in v)))
    v = [R[t]["d"][("forall", "min-target", "mean-target")] for t in a.tags]
    say("P282 min − mean 의 CI 하한 > 0 인 모델이 1개 이상: " + ", ".join(f"{NAMES[t]} {f3(x)}" for t, x in zip(a.tags, v)) + " -> " + verdict_word(any(x[1] > 0 for x in v)))


# ------------------------------------------------------------------ 재현 관문 (7B 의 기존 결과. 새 결과를 읽지 않는다)
def gate(a, say) -> None:
    ok = True

    def check(name, got, want, tol):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        say(f"  {'OK ' if good else '불일치'} {name}: {got:+.4f} (문서 값 {want:+.3f})")

    say("######## 재현 관문 1: 7B 의 자유 형식 CoT (results_tables.md 29절, 29-1절)")
    r = cot_one("qwen7b", argparse.Namespace(**{**vars(a), "out": None}), np.random.default_rng(0), lambda *x: None)
    check("자연 완료율", r["rate"], 1.0, 1e-9)
    check("정확도 N=2 − N=8", r["d_acc"], .190, .0005)
    check("AUROC 하락", r["d_auc"], .166, .0005)
    check("N=8 AUROC − 사진별 분해 기준선", r["d_m1"][0], -.306, .0005)
    check("정확도 Z − D", r["d_zd"][0], .029, .0005)
    want = {2: (83, 0), 4: (99, 2), 6: (100, 14), 8: (95, 37)}
    good = r["text"] == want
    ok &= good
    say(f"  {'OK ' if good else '불일치'} 부정 표현을 적은 문항 / 그중 최종 Yes: {r['text']} (문서 값 {want})")
    say("######## 재현 관문 2: 7B 학생의 Open Images (results_tables.md 28절)")
    r = oi_one("qwen7b", a, np.random.default_rng(0), lambda *x: None)
    for key, want in (("min_mean_all", .055), ("min_van_all", .064), ("mean_van_all", .008), ("min_van_notall", .065)):
        check(key, r["d"][key][0], want, .0005)
    for name, qf, w_auc, w_g in (("바닐라", "all", .788, .85), ("min-target", "all", .851, .57), ("mean-target", "all", .797, .89), ("min-target", "notall_a", .844, .31)):
        check(f"{name} {CELL[qf]} AUROC", r["T"][name].loc[qf, "auc"], w_auc, .0005)
        check(f"{name} {CELL[qf]} γ", r["T"][name].loc[qf, "gamma"], w_g, .005)
    say("######## 재현 관문 3: 7B 의 Visual Haystacks (results_tables.md 14절)")
    r = vhs_one("qwen7b", a, lambda *x: None)
    for key, want in ((("forall", "min-target", "바닐라"), .026), (("forall", "mean-target", "바닐라"), .006), (("forall", "min-target", "mean-target"), .020)):
        check(" − ".join(key[1:]) + " (All)", r["d"][key][0], want, .0005)
    check("바닐라 All AUROC(N=5) − AUROC(N=20)", r["drop"][0], .838 - .744, .001)
    say("재현 관문: " + ("모두 통과" if ok else "불일치 있음"))
    if not ok:
        sys.exit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["gate", "cot", "oi", "vhs"])
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--cot_raw", default="results/cot_long/raw")
    ap.add_argument("--base_raw", default="results/coco2017_custom/raw")
    ap.add_argument("--oi_raw", default="results/openimages/raw")
    ap.add_argument("--oi_qdir", default="data/openimages")
    ap.add_argument("--vhs_raw", default="results/vhs/raw")
    ap.add_argument("--vhs_q", default="data/vhs/quant.jsonl")
    ap.add_argument("--out", default=os.environ.get("OUT", "results/ext0102/analysis"))
    ap.add_argument("--nb", type=int, default=2000)
    a = ap.parse_args(argv)
    pd.set_option("display.width", 300)
    L: list[str] = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        L.append(s)

    if a.cmd == "gate":
        return gate(a, say)
    a.tags = a.tags or {"cot": ["internvl8b", "qwen3vl8b", "gemma4"], "oi": ["qwen3b", "internvl8b"], "vhs": ["qwen3b", "internvl8b"]}[a.cmd]
    os.makedirs(a.out, exist_ok=True)
    {"cot": cot, "oi": oi, "vhs": vhs}[a.cmd](a, say)
    Path(a.out, f"{a.cmd}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
