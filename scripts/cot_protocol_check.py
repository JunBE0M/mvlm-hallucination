"""단계별 추론 평가 규약의 검증 (docs/final_verification.md 2절). 기존 원자료의 재집계이며 사전 예측이 없다. CPU, 레포 루트에서:

    python scripts/cot_protocol_check.py [--seed 1] [--nb 1000] [--out results/cot/analysis]

출력: <out>/protocol_check.txt, protocol_cases.csv, protocol_external.csv

2.1 생성 조건 (Z·S·SR·SL) 의 문항을 세 가지로 나눈다.
      자연 완료: 모델이 "Final answer:" 와 Yes/No 를 끝까지 썼다.
      답 없음  : "Final answer:" 는 썼지만 그 뒤에 Yes/No 가 없다 (상한에서 끊김).
      붙여 읽음: 모델이 "Final answer:" 를 쓰지 않아 평가 코드가 붙였다.
    각각의 AUC·γ (γ 는 최소 쌍의 양쪽이 모두 그 경우일 때), 기존 혼합 값, 전체 문항 정확도 (답을 내지 못한 문항은 오답),
    자연 완료 문항의 정확도, 완료율·형식 준수율·절단율, 공통 문항 비교, 생성 상한이 충분했는지.
2.2 점수를 읽은 자리의 최상위 토큰, 공백 변형과 공백 없는 변형의 일치, N × 정답별 점수 분포.
2.3 반사실 주입 F: 같은 문항에서 O 대비 판정 변화율과 점수 변화량.
2.4 외부 AND·OR: 판독 오류와 집계 불일치를 따로, 그리고 함께 일어난 경우.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cot_checks import FAM, GEN, NAMES, cap_of, files, load  # noqa: E402
from src.bench_mih import auc  # noqa: E402


def gamma_pairs(d: pd.DataFrame, col: str = "m") -> tuple[float, int]:
    """∀ 최소 쌍의 γ 와 쓴 쌍 수 (양쪽이 모두 d 에 있는 쌍만)."""
    f = d[d.fam == "forall"]
    P = f.pivot_table(index=["pair_id", "N"], columns="yes", values=col).dropna()
    if P.empty or not {True, False} <= set(P.columns):
        return float("nan"), 0
    dl = (P[True] - P[False]).reset_index(name="delta")
    Ns = sorted(dl.N.unique())
    mu = np.array([dl[dl.N == n].delta.mean() for n in Ns])
    g = float("nan") if len(Ns) < 3 or (mu <= 0).any() else float(-np.polyfit(np.log(Ns), np.log(mu), 1)[0])
    return g, len(dl)


def auc_ci(d: pd.DataFrame, nb: int, rng) -> str:
    if len(d) < 10 or d.yes.nunique() < 2:
        return "—"
    m, y = d.m.to_numpy(float), d.yes.to_numpy()
    bs = []
    for _ in range(nb):
        s = rng.integers(0, len(m), len(m))
        if y[s].min() != y[s].max():
            bs.append(auc(m[s], y[s]))
    return f"{auc(m, y):.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"


def gamma_ci(d: pd.DataFrame, nb: int, rng) -> str:
    g, n = gamma_pairs(d)
    if np.isnan(g):
        return f"— ({n}쌍)"
    f = d[d.fam == "forall"]
    P = f.pivot_table(index=["pair_id", "N"], columns="yes", values="m").dropna()
    dl = (P[True] - P[False]).reset_index(name="delta")
    groups = {n_: v.delta.to_numpy() for n_, v in dl.groupby("N")}
    Ns = sorted(groups)
    bs = []
    for _ in range(nb):
        mu = np.array([rng.choice(groups[k], len(groups[k])).mean() for k in Ns])
        if (mu > 0).all():
            bs.append(-np.polyfit(np.log(Ns), np.log(mu), 1)[0])
    return f"{g:.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}] ({n}쌍)" if len(bs) > 0.9 * nb else f"{g:.2f} ({n}쌍)"


def cases(d: pd.DataFrame, cond: str) -> pd.Series:
    c = np.where(d.format_fail == 1, "붙여 읽음", np.where(d.gen_answer.isna(), "답 없음", "자연 완료"))
    return pd.Series(c, index=d.index)


# ------------------------------------------------------------------ 2.1
def part_21(a, say, rng) -> pd.DataFrame:
    rows = []
    say("######## 2.1 생성 조건의 세 경우와 지표. 점수 m 은 세 경우 모두 'Final answer:' 다음 토큰에서 읽는다.")
    say("  자연 완료·답 없음은 모델이 쓴 'Final answer:' 뒤, 붙여 읽음은 평가 코드가 붙인 'Final answer:' 뒤다.")
    for split, cond, tag in files(a):
        if cond not in GEN:
            continue
        d = load(a, tag, split, cond)
        d["case"] = cases(d, cond)
        cap = cap_of(cond, d.N)
        d["cut"] = d.n_gen_tokens.to_numpy() >= cap
        for fam in ("forall", "exists"):
            g = d[d.fam == fam]
            if g.empty:
                continue
            nat, forced, noans = g[g.case == "자연 완료"], g[g.case == "붙여 읽음"], g[g.case == "답 없음"]
            okf = (g.verdict_format_ok == 1) if g.verdict_format_ok.notna().any() else pd.Series(True, index=g.index)
            pairs = g.pair_id.nunique() if fam == "forall" else 0
            r = dict(모델=NAMES.get(tag, tag), 문항=split, 조건=cond, 질문=FAM[fam], n=len(g), 자연완료=len(nat), 답없음=len(noans), 붙여읽음=len(forced),
                     완료율=len(nat) / len(g), 형식준수율=float(((g.case == "자연 완료") & okf).mean()), 절단율=float(g.cut.mean()),
                     전체정확도=float((g.gen_answer == g.answer).sum() / len(g)),
                     자연완료_정확도=float((nat.gen_answer == nat.answer).mean()) if len(nat) else np.nan,
                     AUC_혼합=auc_ci(g, a.nb, rng), AUC_자연완료=auc_ci(nat, a.nb, rng), AUC_붙여읽음=auc_ci(forced, a.nb, rng))
            if fam == "forall":
                r.update(γ_혼합=gamma_ci(g, a.nb, rng), γ_자연완료=gamma_ci(nat, a.nb, rng), γ_붙여읽음=gamma_ci(forced, a.nb, rng), 전체_쌍=pairs)
            rows.append(r)
    T = pd.DataFrame(rows)
    show = ["모델", "문항", "조건", "질문", "n", "자연완료", "답없음", "붙여읽음", "완료율", "형식준수율", "절단율", "전체정확도", "자연완료_정확도"]
    say(T[show].round(3).to_string(index=False))
    say("\nAUC [문항 재추출 95% CI] 와 γ [쌍 재추출 95% CI] (괄호는 쓴 최소 쌍 수. 양쪽이 모두 그 경우인 쌍만)")
    say(T[["모델", "문항", "조건", "질문", "AUC_혼합", "AUC_자연완료", "AUC_붙여읽음", "γ_혼합", "γ_자연완료", "γ_붙여읽음", "전체_쌍"]].fillna("").to_string(index=False))

    # N 별 자연 완료 수 (∀)
    say("\nN 별 자연 완료 문항 수 / 문항 수 (∀)")
    t = []
    for split, cond, tag in files(a):
        if cond not in GEN:
            continue
        d = load(a, tag, split, cond)
        f = d[d.fam == "forall"]
        ok = (f.format_fail == 0) & f.gen_answer.notna()
        t.append({"모델": NAMES.get(tag, tag), "문항": split, "조건": cond, **{f"N={n}": f"{int(ok[f.N == n].sum())}/{int((f.N == n).sum())}" for n in sorted(f.N.unique())}})
    say(pd.DataFrame(t).fillna("").to_string(index=False))

    # 공통 문항 비교 (7B test ∀)
    say("\n공통 문항 비교 (Qwen2.5-VL-7B, test, ∀). 모든 조건에서 같은 문항만 쓴다.")
    D0 = load(a, "qwen7b", "test", "D")
    C = {c: load(a, "qwen7b", "test", c) for c in ("R", "Z", "S", "SR", "SL", "O")}
    fa = D0[D0.fam == "forall"].index
    nat = {c: set(C[c].index[(C[c].format_fail == 0) & C[c].gen_answer.notna()]) & set(fa) for c in C}
    for label, conds in (("S·SR·SL 이 모두 자연 완료", ("S", "SR", "SL")), ("Z 가 자연 완료", ("Z",)), ("Z·S·SR·SL 이 모두 자연 완료", ("Z", "S", "SR", "SL"))):
        common = sorted(set.intersection(*[nat[c] for c in conds]))
        t = []
        for c in ("D", "R", *conds, "O"):
            x = (D0 if c == "D" else C[c]).loc[common]
            g, npair = gamma_pairs(x)
            t.append({"조건": c, "문항": len(x), "정답 Yes/No": f"{int(x.yes.sum())}/{int((~x.yes).sum())}", "AUC": round(auc(x.m, x.yes), 3) if x.yes.nunique() == 2 else np.nan,
                      "정확도": round(float((x.gen_answer == x.answer).mean()), 3), "γ (쌍)": f"{g:.2f} ({npair})" if not np.isnan(g) else f"— ({npair})",
                      **{f"N={n}": int((x.N == n).sum()) for n in (2, 4, 6, 8)}})
        say(f"- {label}: {len(common)}문항")
        say(pd.DataFrame(t).to_string(index=False))

    # 생성 상한이 충분했는가
    say("\n생성 상한 (S·SR·SL 은 8N + 24, Z 는 128) 과 실제 생성 토큰. 판정 형식이 틀린 응답의 원인.")
    t = []
    for split, cond, tag in files(a):
        if cond not in ("S", "SR", "SL"):
            continue
        d = load(a, tag, split, cond)
        cap = cap_of(cond, d.N)
        d["cut"] = d.n_gen_tokens.to_numpy() >= cap
        d["ratio"] = d.n_gen_tokens.to_numpy() / cap
        for fam in ("forall", "exists"):
            g = d[d.fam == fam]
            bad = g[g.verdict_format_ok != 1]
            ok = g[(g.verdict_format_ok == 1) & (g.format_fail == 0)]
            lit = bad.gen_text.astype(str).str.contains("Image k", case=False)
            t.append({"모델": NAMES.get(tag, tag), "문항": split, "조건": cond, "질문": FAM[fam], "문항수": len(g), "판정 형식 틀림": len(bad),
                      "그중 상한에서 끊김": int(bad.cut.sum()), "판정 줄 0개": int((bad.n_verdict_lines == 0).sum()),
                      "줄 수 모자람": int(((bad.n_verdict_lines > 0) & (bad.n_verdict_lines < bad.N)).sum()),
                      "'Image k' 를 글자 그대로": int(lit.sum()),
                      "형식 맞은 응답의 토큰 ÷ 상한 (중앙값 / 최대)": f"{ok.ratio.median():.2f} / {ok.ratio.max():.2f}" if len(ok) else "—"})
    say(pd.DataFrame(t).to_string(index=False))
    return T


# ------------------------------------------------------------------ 2.2
def part_22(a, say):
    say("\n######## 2.2 점수를 읽은 자리와 답 토큰 (원자료로 확인할 수 있는 것)")
    t = []
    for split, cond, tag in files(a):
        d = load(a, tag, split, cond)
        top = d.top1_token.astype(str)
        sp, ns = top.isin([" Yes", " No"]), top.isin(["Yes", "No"])
        var = "m_nospace" if cond in ("D", "R") else "m_space"
        other = "m_space" if cond in ("D", "R") else "m_nospace"
        yn = sp | ns
        t.append({"모델": NAMES.get(tag, tag), "문항": split, "조건": cond, "n": len(d), "쓴 변형": "공백 없음" if cond in ("D", "R") else "공백 붙음",
                  "최상위 토큰이 공백 붙은 Yes/No": round(float(sp.mean()), 3), "공백 없는 Yes/No": round(float(ns.mean()), 3),
                  "그 밖": int((~yn).sum()), "m 의 부호 = 최상위 토큰": round(float(((d[var] > 0) == top.str.strip().eq("Yes"))[yn].mean()), 3),
                  "두 변형의 부호 일치": round(float(((d[var] > 0) == (d[other] > 0)).mean()), 3),
                  "∀ AUC (쓴 변형 / 다른 변형)": f"{auc(d[d.fam == 'forall'][var], d[d.fam == 'forall'].yes):.3f} / {auc(d[d.fam == 'forall'][other], d[d.fam == 'forall'].yes):.3f}"})
    say(pd.DataFrame(t).to_string(index=False))
    say("\nN × 정답별 점수 m (∀). 평균 / 표준편차 / m > 0 인 비율 (= 임계값 0 에서 Yes 로 판정)")
    for split, cond, tag in (("test", "D", "qwen7b"), ("test", "O", "qwen7b"), ("test", "O", "qwen3b"), ("test", "O", "internvl8b"), ("test_extN", "O", "qwen7b"),
                             ("test", "S", "qwen7b"), ("test", "SR", "qwen7b")):
        d = load(a, tag, split, cond)
        if d is None:
            continue
        f = d[d.fam == "forall"]
        r = []
        for ans in ("Yes", "No"):
            x = {"정답": ans}
            for n in sorted(f.N.unique()):
                g = f[(f.N == n) & (f.answer == ans)].m
                x[f"N={n}"] = f"{g.mean():+.2f} / {g.std():.2f} / {100 * (g > 0).mean():.0f}%"
            r.append(x)
        say(f"- {NAMES[tag]} · {split} · {cond}: ∀ AUC {auc(f.m, f.yes):.3f}, 임계값 0 정확도 {100 * ((f.m > 0) == f.yes).mean():.1f}%")
        say(pd.DataFrame(r).to_string(index=False))


# ------------------------------------------------------------------ 2.3
def part_23(a, say, rng):
    say("\n######## 2.3 반사실 주입 F: 같은 문항에서 사진은 그대로 두고 판정 한 줄만 바꿨을 때 (O 대비). Qwen2.5-VL-7B, ∀.")
    for split in ("test", "test_extN"):
        F, O = load(a, "qwen7b", split, "F"), load(a, "qwen7b", split, "O")
        if F is None:
            continue
        O = O.loc[F.index]
        dm = F.m - O.m
        changed = F.gen_answer != O.gen_answer
        t = []
        for name, sel in (("모두 있음: Present → Absent 한 줄", F.yes), ("한 장 없음: Absent → Present", ~F.yes)):
            for n in [*sorted(F.N.unique()), 0]:
                s = sel & ((F.N == n) if n else True)
                x = dm[s].to_numpy()
                b = x[rng.integers(0, len(x), (a.nb, len(x)))].mean(1)
                un = s & ~changed
                t.append({"바꾼 것": name, "N": n or "전체", "문항": int(s.sum()), "판정이 바뀐 비율": f"{100 * changed[s].mean():.1f}%",
                          "점수 변화 평균 [95% CI]": f"{x.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]",
                          "판정이 안 바뀐 문항의 점수 변화": f"{dm[un].mean():+.2f} ({int(un.sum())})" if un.any() else "—",
                          "사진 기준 정답과 일치": f"{100 * (F.gen_answer == F.answer)[s].mean():.1f}%",
                          "써 넣은 판정의 논리적 결과와 일치": f"{100 * (F.gen_answer == F.text_answer)[s].mean():.1f}%"})
        say(f"--- {split}")
        say(pd.DataFrame(t).to_string(index=False))


# ------------------------------------------------------------------ 2.4
def part_24(a, say) -> pd.DataFrame:
    say("\n######## 2.4 외부 AND·OR: 모델이 쓴 판정 줄을 Python 에서 합친 답과 모델의 최종 답. 분석 대상 = 판정 형식이 맞고 최종 답이 있는 문항.")
    rows = []
    for split, cond, tag in files(a):
        if cond not in ("S", "SR", "SL"):
            continue
        d = load(a, tag, split, cond)
        for fam in ("forall", "exists"):
            g0 = d[d.fam == fam]
            g = g0[(g0.verdict_format_ok == 1) & g0.gen_answer.notna()].copy()
            if g.empty:
                continue
            V = g.verdicts.map(json.loads)
            truth = [[k in set(json.loads(p)) for k in range(n)] for p, n in zip(g.present_positions, g.N)]
            g["all_ok"] = [v == t for v, t in zip(V, truth)]
            lines = sum(len(v) for v in V)
            hit = sum(int(x == y) for v, t in zip(V, truth) for x, y in zip(v, t))
            # 결정적인 한 장: ∀ 정답 No 의 없는 사진, ∃ 정답 Yes 의 있는 사진
            dec = g[(g.answer == ("No" if fam == "forall" else "Yes"))]
            if fam == "forall":
                rec = [json.loads(v)[json.loads(ab)[0]] is False for v, ab in zip(dec.verdicts, dec.absent_positions)]
            else:
                rec = [json.loads(v)[json.loads(pp)[0]] is True for v, pp in zip(dec.verdicts, dec.present_positions)]
            incons = g.gen_answer != g.implied_answer
            verr = ~g.all_ok
            fin_ok, ext_ok = g.gen_answer == g.answer, g.implied_answer == g.answer
            rows.append({"모델": NAMES.get(tag, tag), "문항": split, "조건": cond, "질문": FAM[fam], "문항수": len(g0), "분석 대상": len(g),
                         "파싱 실패율": round(1 - len(g) / len(g0), 3), "사진별 판독 정확도": round(hit / lines, 3),
                         "모든 판독이 맞은 문항": round(float(g.all_ok.mean()), 3), "결정적 사진 재현율": round(float(np.mean(rec)), 3) if len(rec) else np.nan,
                         "모델 최종 답 정확도": round(float(fin_ok.mean()), 3), "외부 집계 정확도": round(float(ext_ok.mean()), 3),
                         "논리 일관성": round(float((~incons).mean()), 3),
                         "판독이 모두 맞을 때 집계 오류율": round(float(incons[g.all_ok].mean()), 3) if g.all_ok.any() else np.nan,
                         "판독 오류만": int((verr & ~incons).sum()), "집계 불일치만": int((~verr & incons).sum()), "둘 다": int((verr & incons).sum()),
                         "둘 다 없음": int((~verr & ~incons).sum()),
                         "최종 답 오답 중: 판독 오류만 / 집계 불일치만 / 둘 다": f"{int((~fin_ok & verr & ~incons).sum())} / {int((~fin_ok & ~verr & incons).sum())} / {int((~fin_ok & verr & incons).sum())}"})
    T = pd.DataFrame(rows)
    say(T.to_string(index=False))
    say("주의: '판독 오류'와 '집계 불일치'가 함께 있는 문항에서는 최종 답이 우연히 맞을 수 있다 (틀린 판독을 틀리게 합쳐 정답이 됨). 그래서 오답의 분해를 따로 적었다.")
    return T


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--raw", default="results/cot/raw")
    ap.add_argument("--base_raw", default="results/coco2017_custom/raw")
    ap.add_argument("--out", default=os.environ.get("OUT", "results/cot/analysis"))
    ap.add_argument("--nb", type=int, default=1000)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 400)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.max_colwidth", 60)
    L = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        L.append(s)

    part_21(a, say, rng).to_csv(f"{a.out}/protocol_cases.csv", index=False)
    part_22(a, say)
    part_23(a, say, rng)
    part_24(a, say).to_csv(f"{a.out}/protocol_external.csv", index=False)
    Path(f"{a.out}/protocol_check.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
