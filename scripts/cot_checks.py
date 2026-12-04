"""단계별 추론 결과의 분모 확인, 외부 집계, 반사실 주입 정리 (docs/cot_prompt_control.md 12절). 사후 분석이다 (사전 예측 없음).
CPU, 레포 루트에서:

    python scripts/cot_checks.py [--seed 1] [--nb 2000] [--out results/cot/analysis]

입력: results/cot/raw/cot_s{S}_{split}_{조건}_{tag}.csv, 직접 답 D 는 <base_raw>/vanilla, 단일 사진 판단은 <base_raw>/m1 (기존 결과).
출력: <out>/checks.txt 와 표 csv (checks_denominators.csv, checks_external.csv, checks_F.csv).

A. 분모: 조건 × 질문 종류마다 문항 수, "Final answer:" 를 쓴 수, 그 뒤에 Yes/No 가 있는 수, 토큰 상한에 닿은 수, 판정 줄 형식이 맞은 수.
B. Z (일반 단계별 추론): N 별로 끝까지 쓴 문항 수와, 그 문항만으로 본 정확도 (같은 문항의 직접 답과 비교).
C. S·SR·SL: 형식·판정 적중·집계 일치율을 ∀ 와 ∃ 로 나눠서.
D. 외부 집계: 모델이 쓴 판정 줄에 모델 밖에서 AND(∀)·OR(∃) 를 적용한 답의 정확도. 판정을 누가 쓰는가 × 누가 합치는가.
E. 반사실 주입 F: 뒤집은 방향별·N 별로 글을 따른 비율, 글 × 사진 2×2 (O 와 합쳐서).
F. 줄의 위치: 답을 정하는 한 줄 (∀ 의 Absent, ∃ 의 Present) 이 첫 줄·중간·마지막 줄일 때의 최종 답. O 는 세 모델, S·SR·SL 은 모델이 스스로 쓴 판정.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bench_mih import auc  # noqa: E402

NAMES = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B", "internvl8b": "InternVL3-8B",
         "llavaov7b": "LLaVA-OV-7B"}
GEN = ("Z", "S", "SR", "SL")
Z_MAX_NEW = 128          # src.cot_eval 과 같은 값
FAM = {"forall": "∀", "exists": "∃"}


def cap_of(cond: str, N) -> np.ndarray:
    return np.full(len(N), Z_MAX_NEW) if cond == "Z" else 8 * np.asarray(N) + 24


def load(a, tag, split, cond) -> pd.DataFrame | None:
    p = (f"{a.base_raw}/vanilla/coco2017_s{a.seed}_e1_{split}_{tag}.csv" if cond == "D" else
         f"{a.base_raw}/m1/coco2017_s{a.seed}_m1_agg_{split}_{tag}.csv" if cond == "M1" else
         f"{a.raw}/cot_s{a.seed}_{split}_{cond}_{tag}.csv")
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p).drop_duplicates("qid").set_index("qid")
    d["fam"] = d.qtype.str.split("_").str[0]
    d["yes"] = d.answer == "Yes"
    d["logit_answer"] = np.where(d.m > 0, "Yes", "No")
    if cond in ("D", "M1"):
        d["gen_answer"] = d["logit_answer"]
    return d


def pct(k, n) -> str:
    return "   —  " if n == 0 else f"{100 * k / n:5.1f}%"


def kn(mask, base=None) -> str:
    """'비율 (k/n)'. base 가 있으면 그 안에서."""
    mask = np.asarray(mask, bool)
    base = np.ones(len(mask), bool) if base is None else np.asarray(base, bool)
    k, n = int((mask & base).sum()), int(base.sum())
    return f"{pct(k, n)} ({k}/{n})"


def boot_diff(x, y, nb, rng) -> tuple[float, float, float]:
    """같은 문항의 0/1 두 열의 평균 차이 x − y 와 문항 재추출 95% CI."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = rng.integers(0, len(x), (nb, len(x)))
    b = x[idx].mean(1) - y[idx].mean(1)
    return float(x.mean() - y.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def files(a):
    out = []
    for p in sorted(glob.glob(f"{a.raw}/cot_s{a.seed}_*.csv")):
        m = re.match(rf"cot_s{a.seed}_(test_extN|test)_([A-Z]+)_(\w+)\.csv", os.path.basename(p))
        if m:
            out.append(m.groups())
    return out


# ------------------------------------------------------------------ A
def part_a(a, say) -> pd.DataFrame:
    rows = []
    for split, cond, tag in files(a):
        d = load(a, tag, split, cond)
        cap = cap_of(cond, d.N)
        for fam, g in d.groupby("fam"):
            c = cap[d.index.get_indexer(g.index)]
            gen = cond in GEN
            hit = (g.n_gen_tokens.to_numpy() >= c) if gen else np.zeros(len(g), bool)
            has_v = g.verdict_format_ok.notna().any()
            rows.append(dict(모델=NAMES.get(tag, tag), 문항=split, 조건=cond, 질문=FAM[fam], 문항수=len(g),
                             Final_씀=int((g.format_fail == 0).sum()) if gen else len(g),
                             답_있음=int(g.gen_answer.notna().sum()), 형식실패=int(g.format_fail.sum()),
                             상한=("128" if cond == "Z" else "8N+24") if gen else "—", 상한_도달=int(hit.sum()),
                             형식실패_중_상한=int((hit & (g.format_fail.to_numpy() == 1)).sum()),
                             판정줄_있음=int((g.n_verdict_lines > 0).sum()) if has_v else -1,
                             판정형식_맞음=int((g.verdict_format_ok == 1).sum()) if has_v else -1,
                             점수_m_있음=int(g.m.notna().sum())))
    T = pd.DataFrame(rows)
    say("######## A. 분모 (조건 × 질문 종류). 점수 m 은 형식이 틀려도 모든 문항에 있다: \"Final answer:\" 를 쓰지 않은 응답은 쓴 글 뒤에 붙여서 읽는다.")
    say(T.to_string(index=False))
    return T


# ------------------------------------------------------------------ B
def part_b(a, say, rng, nb):
    z, d0 = load(a, "qwen7b", "test", "Z"), load(a, "qwen7b", "test", "D")
    if z is None:
        return
    d0 = d0.loc[z.index]
    say("\n######## B. Z (일반 단계별 추론), Qwen2.5-VL-7B, ∀ 800문항. 생성 상한 128토큰.")
    has = z.gen_answer.notna()
    hit = z.n_gen_tokens >= Z_MAX_NEW
    zl = z.z_last_answer.notna()
    rows = []
    for n in [*sorted(z.N.unique()), 0]:
        s = (z.N == n) if n else pd.Series(True, index=z.index)
        hs = has & s
        rows.append({"N": n or "전체", "문항": int(s.sum()), "상한 도달": int((hit & s).sum()), "Final 씀": int(((z.format_fail == 0) & s).sum()),
                     "답 있음": int(hs.sum()), "정답 Yes/No (답 있음)": f"{int((hs & z.yes).sum())}/{int((hs & ~z.yes).sum())}",
                     "Z 생성 답 정확도 (답 있음)": kn(z.gen_answer == z.answer, hs),
                     "같은 문항의 직접 답 D": kn(d0.gen_answer == d0.answer, hs),
                     "Z 붙여 읽은 logit 정확도 (전체)": kn(z.logit_answer == z.answer, s),
                     "D (전체)": kn(d0.gen_answer == d0.answer, s),
                     "글 안의 마지막 Yes/No 정확도": kn(z.z_last_answer == z.answer, zl & s)})
    say(pd.DataFrame(rows).to_string(index=False))
    for n in (2, 4):
        s = has & (z.N == n)
        if z.yes[s].nunique() == 2:
            say(f"N={n}, 답이 있는 {int(s.sum())}문항만: ∀ AUC  Z {auc(z.m[s], z.yes[s]):.3f} | D {auc(d0.m[s], d0.yes[s]):.3f}")
    s = ~has
    say(f"끝까지 쓰지 못한 {int(s.sum())}문항만 (\"Final answer:\" 를 붙여 읽음): ∀ AUC  Z {auc(z.m[s], z.yes[s]):.3f} | D {auc(d0.m[s], d0.yes[s]):.3f}")
    say(f"생성 토큰: 평균 {z.n_gen_tokens.mean():.1f}, 중앙값 {z.n_gen_tokens.median():.0f}, 최소 {z.n_gen_tokens.min()}, 상한 도달 {kn(hit)}")
    t = z[zl & ~has]
    say(f"'글 안의 마지막 Yes/No' (사전 예측 P95 뒷부분의 지표): 값이 있는 {int(zl.sum())}문항 = 끝까지 쓴 {int((zl & has).sum())} + 끝까지 못 쓴 {len(t)}.")
    say(f"  끝까지 못 쓴 {len(t)}문항에서 읽힌 값: {t.z_last_answer.value_counts().to_dict()} (정답 분포 {t.answer.value_counts().to_dict()}). "
        "설명 문장의 'no' (예: 'There is no cat') 를 답으로 읽은 것이다.")
    say(f"  같은 {int(zl.sum())}문항의 직접 답 정확도 {kn(d0.gen_answer == d0.answer, zl)} | 답이 없는 문항을 오답으로 세면 {kn(z.z_last_answer == z.answer)}")
    for label, s in (("답이 있는 문항 전체", has), ("N=2 의 답이 있는 문항", has & (z.N == 2))):
        x, lo, hi = boot_diff((z.gen_answer == z.answer)[s], (d0.gen_answer == d0.answer)[s], nb, rng)
        say(f"  {label} {int(s.sum())}개, 같은 문항에서 Z − D: {100 * x:+.1f}%p [{100 * lo:+.1f}, {100 * hi:+.1f}]")


# ------------------------------------------------------------------ C, D
def line_acc(g: pd.DataFrame) -> tuple[int, int]:
    """판정 줄 단위 적중 (맞은 줄 수, 읽힌 줄 수). 형식이 틀려도 읽힌 줄은 센다."""
    k = n = 0
    for v, pp, N in zip(g.verdicts, g.present_positions, g.N):
        if not isinstance(v, str):
            continue
        pres = set(json.loads(pp) if isinstance(pp, str) else pp)
        for i, x in enumerate(json.loads(v)):
            if x is not None:
                n += 1
                k += int(x == (i in pres))
    return k, n


def lenient_or(g: pd.DataFrame) -> pd.Series:
    """∃ 의 느슨한 외부 OR: 읽힌 줄 가운데 Present 가 하나라도 있으면 Yes, 형식이 맞고 모두 Absent 면 No, 그 밖은 정할 수 없음."""
    out = []
    for v, ok in zip(g.verdicts, g.verdict_format_ok):
        xs = [x for x in json.loads(v)] if isinstance(v, str) else []
        out.append("Yes" if any(x is True for x in xs) else ("No" if ok == 1 else None))
    return pd.Series(out, index=g.index, dtype=object)


def part_cd(a, say, rng) -> pd.DataFrame:
    rows = []
    say("\n######## C. S·SR·SL 을 ∀ 와 ∃ 로 나눠서. 집계 일치율 = 생성 답이 자기 판정 줄의 AND(∀)·OR(∃) 와 같은 비율 (판정 형식이 맞고 답이 있는 문항).")
    for split, cond, tag in files(a):
        if cond not in ("S", "SR", "SL"):
            continue
        d = load(a, tag, split, cond)
        d0, m1 = load(a, tag, split, "D"), load(a, tag, split, "M1")
        say(f"\n--- {NAMES.get(tag, tag)} · {split} · {cond}")
        out = []
        for fam in ("forall", "exists"):
            for n in [0, *sorted(d.N.unique())]:
                g = d[(d.fam == fam) & ((d.N == n) if n else True)]
                if not len(g):
                    continue
                has, okf = g.gen_answer.notna(), g.verdict_format_ok == 1
                cov = has & okf
                k, nl = line_acc(g)
                r = {"질문": FAM[fam], "N": n or "전체", "문항": len(g), "Final 씀": int((g.format_fail == 0).sum()),
                     "판정 형식 맞음": int(okf.sum()), "줄 단위 판정 적중": f"{pct(k, nl)} ({k}/{nl})",
                     "집계 일치율": kn(g.gen_answer == g.implied_answer, cov),
                     "생성 답 정확도 (답 있음)": kn(g.gen_answer == g.answer, has),
                     "logit 정확도 (전체)": kn(g.logit_answer == g.answer)}
                out.append(r)
                # D: 외부 집계. 판정 형식이 맞은 문항에서 모델의 최종 답과 외부 AND·OR 를 같은 문항으로 비교
                e = dict(모델=NAMES.get(tag, tag), 문항=split, 조건=cond, 질문=FAM[fam], N=n or "전체", 문항수=len(g), 형식맞음=int(cov.sum()))
                gc = g[cov]
                e["모델_최종답"] = float((gc.gen_answer == gc.answer).mean()) if len(gc) else np.nan
                e["외부_집계"] = float((gc.implied_answer == gc.answer).mean()) if len(gc) else np.nan
                e["외부_집계_전체기준"] = float(((g.implied_answer == g.answer) & cov).sum() / len(g))   # 형식이 틀린 문항은 오답으로
                e["모델_최종답_전체기준"] = float((g.logit_answer == g.answer).mean())
                if len(gc) > 1:
                    e["차이"], e["차이_하한"], e["차이_상한"] = boot_diff(gc.implied_answer == gc.answer, gc.gen_answer == gc.answer, a.nb, rng)
                for name, ref in (("직접답_D", d0), ("단일사진_외부집계_m1", m1)):
                    if ref is not None and len(gc):
                        rr = ref.reindex(gc.index)
                        e[name] = float((rr.gen_answer == rr.answer).mean())
                for ans in ("Yes", "No"):
                    ga = gc[gc.answer == ans]
                    e[f"모델_최종답_정답{ans}"] = float((ga.gen_answer == ga.answer).mean()) if len(ga) else np.nan
                    e[f"외부_집계_정답{ans}"] = float((ga.implied_answer == ga.answer).mean()) if len(ga) else np.nan
                    e[f"n_정답{ans}"] = len(ga)
                if fam == "exists":
                    lo = lenient_or(g)
                    e["느슨한_OR_정해짐"] = int(lo.notna().sum())
                    e["느슨한_OR"] = float((lo[lo.notna()] == g.answer[lo.notna()]).mean()) if lo.notna().any() else np.nan
                rows.append(e)
        say(pd.DataFrame(out).to_string(index=False))
    E = pd.DataFrame(rows)
    say("\n######## D. 외부 집계: 모델이 쓴 판정 줄에 모델 밖에서 AND(∀)·OR(∃) 를 적용. 판정 형식이 맞고 답이 있는 문항에서 같은 문항으로 비교.")
    say("열: 모델_최종답 = 모델이 쓴 최종 답의 정확도 / 외부_집계 = 판정 줄에 규칙을 적용한 답의 정확도 / 차이 = 외부 − 모델 [문항 재추출 95% CI]")
    say("    직접답_D = 같은 문항의 직접 답 (임계값 0) / 단일사진_외부집계_m1 = 사진을 한 장씩 따로 넣은 점수의 min(∀)·max(∃) 를 임계값 0 으로")
    say("    *_전체기준 = 형식이 틀린 문항을 외부 집계에서는 오답으로, 모델 쪽은 붙여 읽은 logit 판정으로 센 값")
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 60)
    f3 = lambda v: "  —  " if pd.isna(v) else f"{100 * v:5.1f}"  # noqa: E731
    for (mo, sp, co), g in E.groupby(["모델", "문항", "조건"], sort=False):
        say(f"\n--- {mo} · {sp} · {co}")
        t = pd.DataFrame({"질문": g.질문, "N": g.N, "형식 맞음/문항": g.형식맞음.astype(str) + "/" + g.문항수.astype(str),
                          "모델 최종 답": g.모델_최종답.map(f3), "외부 집계": g.외부_집계.map(f3),
                          "차이 [95% CI] %p": [("—" if pd.isna(x) else f"{100 * x:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
                                              for x, lo, hi in zip(g.get("차이", np.nan), g.get("차이_하한", np.nan), g.get("차이_상한", np.nan))],
                          "정답 Yes: 모델/외부": g.모델_최종답_정답Yes.map(f3) + " / " + g.외부_집계_정답Yes.map(f3),
                          "정답 No: 모델/외부": g.모델_최종답_정답No.map(f3) + " / " + g.외부_집계_정답No.map(f3),
                          "직접 답 D": g.get("직접답_D", pd.Series(np.nan, index=g.index)).map(f3),
                          "단일 사진 + 외부": g.get("단일사진_외부집계_m1", pd.Series(np.nan, index=g.index)).map(f3),
                          "전체 기준: 모델/외부": g.모델_최종답_전체기준.map(f3) + " / " + g.외부_집계_전체기준.map(f3)})
        say(t.to_string(index=False))
        ex = g[g.질문 == "∃"]
        if len(ex) and ex.느슨한_OR_정해짐.notna().any():
            say("  ∃ 느슨한 외부 OR (읽힌 줄에 Present 가 있으면 Yes): " +
                ", ".join(f"N={r.N} {f3(r.느슨한_OR).strip()}% ({int(r.느슨한_OR_정해짐)}/{r.문항수} 정해짐)" for r in ex.itertuples()))
    return E


def part_d_summary(a, say):
    """판정을 누가 쓰는가 × 누가 합치는가 (∀, 생성 답 정확도, N 별)."""
    say("\n######## D-요약. ∀ 정확도 (%): 판정을 누가 쓰는가 × 누가 합치는가. 괄호는 정답 No 문항 / 정답 Yes 문항.")
    for tag in ("qwen7b", "qwen3b", "internvl8b"):
        for split in ("test", "test_extN"):
            S, O, D0, M1 = (load(a, tag, split, c) for c in ("S", "O", "D", "M1"))
            if S is None or O is None:
                continue
            SR = load(a, tag, split, "SR")
            say(f"\n--- {NAMES[tag]} · {split}")
            rows = []

            def row(name, d, col, base=None):
                f = d[d.fam == "forall"]
                if base is not None:
                    f = f[base.reindex(f.index).fillna(False).to_numpy()]
                r = {"조합": name}
                for n in [*sorted(f.N.unique()), 0]:
                    g = f[f.N == n] if n else f
                    ok = g[col] == g.answer
                    r[f"N={n}" if n else "전체"] = f"{100 * ok.mean():5.1f} ({100 * ok[~g.yes].mean():.0f}/{100 * ok[g.yes].mean():.0f})"
                r["문항"] = len(f)
                rows.append(r)
            cov = (S.verdict_format_ok == 1) & S.gen_answer.notna()
            row("직접 답 D (판정 없음)", D0, "gen_answer")
            row("모델 판정 + 모델이 합침 (S)", S, "gen_answer", cov)
            row("모델 판정 + 외부 AND (S 의 판정 줄)", S, "implied_answer", cov)
            if SR is not None:
                cr = (SR.verdict_format_ok == 1) & SR.gen_answer.notna()
                row("모델 판정 + 규칙 명시 + 모델이 합침 (SR)", SR, "gen_answer", cr)
                row("모델 판정 + 외부 AND (SR 의 판정 줄)", SR, "implied_answer", cr)
            row("정답 판정 + 모델이 합침 (O)", O, "gen_answer")
            rows.append({"조합": "정답 판정 + 외부 AND", **{c: "100.0 (100/100)" for c in rows[0] if c not in ("조합", "문항")}, "문항": rows[0]["문항"]})
            if M1 is not None:
                row("단일 사진 판단 + 외부 min (m1, 임계값 0)", M1, "gen_answer")
            say(pd.DataFrame(rows).to_string(index=False))


# ------------------------------------------------------------------ E
def part_e(a, say, rng) -> pd.DataFrame:
    rows = []
    say("\n######## E. 반사실 주입 F (Qwen2.5-VL-7B, ∀). O 에서 한 줄만 뒤집어 글이 뜻하는 답이 사진과 반대가 되게 한다.")
    say("  정답 Yes 문항 (사진 모두 있음): 무작위 한 줄을 Absent 로 -> 글이 뜻하는 답 No")
    say("  정답 No 문항 (사진 한 장 없음): 그 사진의 줄을 Present 로 -> 글이 뜻하는 답 Yes (모든 줄이 Present)")
    for split in ("test", "test_extN"):
        F, O = load(a, "qwen7b", split, "F"), load(a, "qwen7b", split, "O")
        if F is None:
            continue
        O = O[O.fam == "forall"]
        say(f"\n--- {split}: 글을 따른 비율 (생성 답 = 글이 뜻하는 답)")
        t = []
        for n in [*sorted(F.N.unique()), 0]:
            g = F[F.N == n] if n else F
            y, no = g[g.yes], g[~g.yes]
            t.append({"N": n or "전체", "전체": kn(g.gen_answer == g.text_answer),
                      "글이 No 를 뜻함 (정답 Yes 문항)": kn(y.gen_answer == y.text_answer),
                      "글이 Yes 를 뜻함 (정답 No 문항)": kn(no.gen_answer == no.text_answer),
                      "AUC (정답 기준)": f"{auc(g.m, g.yes):.3f}", "AUC (글이 뜻하는 답 기준)": f"{auc(g.m, g.text_answer == 'Yes'):.3f}"})
        say(pd.DataFrame(t).to_string(index=False))
        say(f"\n--- {split}: 글 × 사진 2×2. 칸마다 최종 답이 Yes 인 비율 / 점수 m 의 평균. 문항은 칸마다 N 당 {int((F.N == F.N.min()).sum() / 2)}개.")
        cells = {("모든 줄 Present", "사진 모두 있음", "O"): O[O.yes], ("모든 줄 Present", "사진 한 장 없음", "F"): F[~F.yes],
                 ("한 줄 Absent", "사진 한 장 없음", "O"): O[~O.yes], ("한 줄 Absent", "사진 모두 있음", "F"): F[F.yes]}
        t = []
        for (txt, img, src), g in cells.items():
            r = {"응답 자리에 쓴 글": txt, "사진": img, "출처": src}
            for n in sorted(g.N.unique()):
                x = g[g.N == n]
                r[f"N={n}"] = f"{100 * (x.gen_answer == 'Yes').mean():5.1f}% / {x.m.mean():+6.2f}"
                rows.append(dict(문항=split, 글=txt, 사진=img, 출처=src, N=n, n=len(x), yes_rate=float((x.gen_answer == "Yes").mean()), m_mean=float(x.m.mean())))
            t.append(r)
        say(pd.DataFrame(t).to_string(index=False))
        # 같은 최소 쌍 안에서: 글의 효과 (사진 고정) 와 사진의 효과 (글 고정)
        P = {k: g.set_index("pair_id").m for k, g in (("Oy", O[O.yes]), ("On", O[~O.yes]), ("Fy", F[F.yes]), ("Fn", F[~F.yes]))}
        idx = P["Oy"].index.intersection(P["On"].index).intersection(P["Fy"].index).intersection(P["Fn"].index)
        N = O[O.yes].set_index("pair_id").N.loc[idx].to_numpy()
        A = {k: v.loc[idx].to_numpy() for k, v in P.items()}
        eff = {"글의 효과, 사진 모두 있음 (O 정답 Yes − F 정답 Yes)": A["Oy"] - A["Fy"],
               "글의 효과, 사진 한 장 없음 (F 정답 No − O 정답 No)": A["Fn"] - A["On"],
               "사진의 효과, 모든 줄 Present (O 정답 Yes − F 정답 No)": A["Oy"] - A["Fn"],
               "사진의 효과, 한 줄 Absent (F 정답 Yes − O 정답 No)": A["Fy"] - A["On"]}
        say(f"\n--- {split}: 같은 최소 쌍 {len(idx)}개 안에서 점수 m 의 차이 평균 [쌍 재추출 95% CI]. 양수 = 앞쪽이 Yes 에 더 가깝다.")
        say("    주의: '한 줄 Absent' 의 줄 위치는 F 가 무작위, O 가 실제로 객체가 없는 사진의 자리라서 서로 다를 수 있다.")
        t = []
        for name, v in eff.items():
            r = {"비교": name}
            for n in sorted(np.unique(N)):
                x = v[N == n]
                b = x[rng.integers(0, len(x), (a.nb, len(x)))].mean(1)
                r[f"N={n}"] = f"{x.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"
            t.append(r)
        say(pd.DataFrame(t).to_string(index=False))
        # 위치를 맞춘 쌍: F 가 뒤집은 자리 = 같은 쌍의 O 에서 Absent 인 자리
        on, fy = O[~O.yes].set_index("pair_id").loc[idx], F[F.yes].set_index("pair_id").loc[idx]
        pos = on.absent_positions.map(lambda s: json.loads(s)[0])
        same = (pos == fy.flipped_pos).to_numpy()
        dm = (fy.m - on.m).to_numpy()[same]
        b = dm[rng.integers(0, len(dm), (a.nb, len(dm)))].mean(1)
        say(f"    Absent 줄의 위치가 같은 쌍 {int(same.sum())}개만: 사진의 효과 (한 줄 Absent) {dm.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"
            f" | 최종 답 No: O {kn((on.gen_answer == 'No').to_numpy(), same)}, F {kn((fy.gen_answer == 'No').to_numpy(), same)}")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ F
def _where(pos, N) -> np.ndarray:
    pos, N = np.asarray(pos), np.asarray(N)
    return np.where(pos == N - 1, "마지막 줄", np.where(pos == 0, "첫 줄", "중간"))


def _pos_table(g: pd.DataFrame, pos, hit) -> tuple[pd.DataFrame, str]:
    """N × 위치별 'k/n'. hit = 그 한 줄대로 답한 문항. 둘째 반환값은 N ≥ 4 합계."""
    w, N, hit = _where(pos, g.N), g.N.to_numpy(), np.asarray(hit, bool)
    t = []
    for n in sorted(np.unique(N)):
        r = {"N": n}
        for name in ("첫 줄", "중간", "마지막 줄"):
            s = (N == n) & (w == name)
            r[name] = f"{int(hit[s].sum())}/{int(s.sum())}"
        t.append(r)
    big = N >= 4
    nl, la = big & (w != "마지막 줄"), big & (w == "마지막 줄")
    return pd.DataFrame(t), f"N ≥ 4 합계: 마지막 줄이 아닐 때 {int(hit[nl].sum())}/{int(nl.sum())}, 마지막 줄일 때 {int(hit[la].sum())}/{int(la.sum())}"


def part_f(a, say):
    say("\n######## F. 줄의 위치. 답을 정하는 한 줄이 어디에 있을 때 최종 답이 그 줄을 따르는가 (맞은 수/문항 수).")
    for split in ("test", "test_extN"):
        for tag in ("qwen7b", "qwen3b", "internvl8b"):
            O = load(a, tag, split, "O")
            if O is None:
                continue
            g = O[O.qtype == "forall_no"]
            t, tot = _pos_table(g, g.absent_positions.map(lambda s: json.loads(s)[0]), g.gen_answer == "No")
            say(f"\n--- {NAMES[tag]} · {split} · O · ∀ 정답 No (Absent 한 줄의 위치별, 최종 답이 No 인 수)")
            say(t.to_string(index=False))
            say("  " + tot)
            g = O[O.qtype == "exists_yes"]
            if len(g):
                t, tot = _pos_table(g, g.present_positions.map(lambda s: json.loads(s)[0]), g.gen_answer == "Yes")
                say(f"--- {NAMES[tag]} · {split} · O · ∃ 정답 Yes (Present 한 줄의 위치별, 최종 답이 Yes 인 수)")
                say(t.to_string(index=False))
                say("  " + tot)
        F = load(a, "qwen7b", split, "F")
        if F is not None:
            g = F[F.yes]
            t, tot = _pos_table(g, g.flipped_pos, g.gen_answer == "No")
            say(f"\n--- Qwen2.5-VL-7B · {split} · F · 정답 Yes 문항에 써 넣은 Absent 한 줄의 위치별, 최종 답이 No 인 수")
            say(t.to_string(index=False))
            say("  " + tot)
    say("\n--- 모델이 스스로 쓴 판정 (∀, 판정 형식 맞음). Absent 를 정확히 한 줄 쓴 응답에서 그 줄의 위치별, 최종 답이 No 인 수")
    for split, cond, tag in files(a):
        if cond not in ("S", "SR", "SL"):
            continue
        d = load(a, tag, split, cond)
        g = d[(d.fam == "forall") & (d.verdict_format_ok == 1) & d.gen_answer.notna()]
        v = g.verdicts.map(json.loads)
        nabs = v.map(lambda x: sum(1 for y in x if y is False))
        one = g[nabs == 1]
        if not len(one):
            continue
        t, tot = _pos_table(one, v[one.index].map(lambda x: x.index(False)), one.gen_answer == "No")
        many, zero = g[nabs >= 2], g[nabs == 0]
        say(f"\n{NAMES.get(tag, tag)} · {split} · {cond}: Absent 0줄 {len(zero)}개 (최종 답 Yes {int((zero.gen_answer == 'Yes').sum())}), "
            f"1줄 {len(one)}개, 2줄 이상 {len(many)}개 (최종 답 No {int((many.gen_answer == 'No').sum())})")
        say(t.to_string(index=False))
        say("  " + tot)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--raw", default="results/cot/raw")
    ap.add_argument("--base_raw", default="results/coco2017_custom/raw")
    ap.add_argument("--out", default=os.environ.get("OUT", "results/cot/analysis"))
    ap.add_argument("--nb", type=int, default=2000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 60)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        lines.append(s)

    part_a(a, say).to_csv(f"{a.out}/checks_denominators.csv", index=False)
    part_b(a, say, rng, a.nb)
    part_cd(a, say, rng).to_csv(f"{a.out}/checks_external.csv", index=False)
    part_d_summary(a, say)
    part_e(a, say, rng).to_csv(f"{a.out}/checks_F.csv", index=False)
    part_f(a, say)
    Path(f"{a.out}/checks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
