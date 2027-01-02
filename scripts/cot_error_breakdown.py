"""자유 형식 CoT 의 오류 종류와 사진 줄 판정 (사후 분석. docs/ext_cot_oi_vhs.md 8-6절). CPU, 새 추론 없음. 레포 루트에서:

    python scripts/cot_error_breakdown.py

COCO test 분할 1 의 All 800문항, 네 모델 (Qwen2.5-VL-7B, InternVL3-8B, Qwen3-VL-8B, Gemma 4 12B).
  1) N 별 직접 답(D)과 CoT(Z)의 거짓 Yes·거짓 No·정확도·AUROC.
     직접 답은 logit 판정 (m > 0 이면 Yes) 이고 800문항을 모두 센다. CoT 는 자연 완료 문항만 센다 (뺀 문항 수를 함께 적는다).
  2) CoT 의 정답 Yes 문항에서 사진 줄에 부정 표현("없다")이 있는가: 거짓 No 와 맞은 Yes 를 나눠 센다.
  3) 정답 Yes 문항의 사진 줄: 줄당 "없다" 비율, 같은 사진의 단일 사진 판정(임계값 0)과의 비교, 독립이라면 나올 문항당 비율.
  4) 사진별 분해 기준선 (min 규칙, 임계값 0) 의 N 별 거짓 Yes·거짓 No·정확도·AUROC.
줄 대응과 부정 표현의 규칙은 scripts/ext_cot_oi_vhs.py 와 scripts/cot_long_text_check.py 의 것을 그대로 쓴다.
출력: <out>/report.txt, by_N.csv, yes_items_text.csv, lines_vs_single.csv, baseline_thr0.csv, N8_false_no_lines.txt (기본 results/ext0102/analysis/cot_errors).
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
import cot_long_analysis as CL  # noqa: E402
from cot_long_text_check import NEG  # noqa: E402
from ext_cot_oi_vhs import NAMES, NS, image_lines  # noqa: E402
from src.bench_mih import auc  # noqa: E402

TAGS = ("qwen7b", "internvl8b", "qwen3vl8b", "gemma4")


def lines_of(r, n: int) -> tuple[dict[int, str], bool]:
    L = {k: v for k, v in image_lines(r.gen_text).items() if 1 <= k <= n}
    return L, all(k in L for k in range(1, n + 1))


def by_n(name: str, D: pd.DataFrame, Z: pd.DataFrame) -> list[dict]:
    rows = []
    for cond, X in (("직접 답", D), ("CoT", Z)):
        for n in [*NS, 0]:
            g = X[X.N == n] if n else X
            gn = g[g.case == "자연 완료"]
            gy, gno = gn[gn.yes], gn[~gn.yes]
            rows.append(dict(모델=name, 조건=cond, N=n or "전체", 문항=len(g), 센_문항=len(gn), 뺀_문항=len(g) - len(gn),
                             거짓Yes=(gno.gen_answer == "Yes").mean(), n_정답No=len(gno), 거짓No=(gy.gen_answer == "No").mean(), n_정답Yes=len(gy),
                             정확도=(gn.gen_answer == gn.answer).mean(), 정확도_미완료는_오답=g.correct.mean(), AUROC=auc(gn.m, gn.yes)))
    return rows


def yes_items_text(name: str, Z: pd.DataFrame, dump: list[str]) -> list[dict]:
    """자연 완료된 정답 Yes 문항: 사진 줄에 부정 표현이 있는 문항 수 (거짓 No 와 맞은 Yes)."""
    nat, rows = Z[(Z.case == "자연 완료") & Z.yes], []
    for n in NS:
        for lab, g in (("거짓 No", nat[(nat.N == n) & (nat.gen_answer == "No")]), ("맞은 Yes", nat[(nat.N == n) & (nat.gen_answer == "Yes")])):
            cnt, full = [], 0
            for q, r in g.iterrows():
                L, ok = lines_of(r, n)
                neg = [k for k, v in L.items() if NEG.search(v)]
                cnt.append(len(neg))
                full += ok
                if n == 8 and lab == "거짓 No":
                    dump.append(f"== {name} | {q} | 부정 표현 줄 {neg}")
                    dump.extend("    " + L[k].strip() for k in neg)
            c = np.array(cnt, int)
            rows.append(dict(모델=name, N=n, 문항군=lab, 문항=len(g), 줄_모두_대응=full, 부정_줄_있음=int((c > 0).sum()),
                             비율=float((c > 0).mean()) if len(c) else float("nan"), 부정_줄_1개=int((c == 1).sum()), 부정_줄_2개=int((c == 2).sum()),
                             부정_줄_3개_이상=int((c >= 3).sum())))
    return rows


def lines_vs_single(name: str, Z: pd.DataFrame, S: pd.DataFrame) -> list[dict]:
    """정답 Yes 문항(모든 사진에 물체가 있다)의 사진 줄: CoT 줄의 '없다' 와 같은 사진의 단일 사진 판정 (m ≤ 0 이면 놓침)."""
    sm = {(r.cls, int(r.image_id)): (float(r.m), int(r.present)) for r in S.itertuples()}
    miss_all, fa_all = float((S[S.present == 1].m <= 0).mean()), float((S[S.present == 0].m > 0).mean())
    nat, rows = Z[(Z.case == "자연 완료") & Z.yes], []
    for n in NS:
        g = nat[nat.N == n]
        tab = np.zeros((2, 2), int)          # [단일 판정이 놓침][CoT 줄이 '없다']
        items = any_neg = no_neg = n_neg = no_noneg = n_noneg = 0
        for q, r in g.iterrows():
            L, ok = lines_of(r, n)
            if not ok:
                continue
            ids = json.loads(r.image_ids) if isinstance(r.image_ids, str) else list(r.image_ids)
            k = 0
            for i in range(1, n + 1):
                m, pres = sm[(r.cls, int(ids[i - 1]))]
                assert pres == 1, (q, i)
                neg = bool(NEG.search(L[i]))
                tab[int(m <= 0), int(neg)] += 1
                k += neg
            items += 1
            any_neg += k > 0
            if k > 0:
                n_neg, no_neg = n_neg + 1, no_neg + (r.gen_answer == "No")
            else:
                n_noneg, no_noneg = n_noneg + 1, no_noneg + (r.gen_answer == "No")
        tot = int(tab.sum())
        p = tab[:, 1].sum() / tot if tot else float("nan")
        rows.append(dict(모델=name, N=n, 정답Yes_자연완료=len(g), 줄_대응된_문항=items, 사진_줄=tot, 줄당_없다=p,
                         같은_사진의_단일_놓침=tab[1].sum() / tot if tot else float("nan"), 독립이면_문항당=1 - (1 - p) ** n if tot else float("nan"),
                         없다_줄_있는_문항=any_neg / items if items else float("nan"), 거짓No=(g.gen_answer == "No").mean(),
                         없다_줄_있을_때_No=f"{no_neg}/{n_neg}", 없다_줄_없을_때_No=f"{no_noneg}/{n_noneg}",
                         단일이_놓친_사진에서_없다=f"{tab[1, 1]}/{tab[1].sum()}", 단일이_맞힌_사진에서_없다=f"{tab[0, 1]}/{tab[0].sum()}",
                         test_전체_단일_놓침=miss_all, test_전체_단일_거짓_있음=fa_all))
    return rows


def baseline_thr0(name: str, B: pd.DataFrame) -> list[dict]:
    rows = []
    for n in NS:
        g = B[B.N == n]
        rows.append(dict(모델=name, N=n, 거짓Yes=((g.m > 0) & ~g.yes).sum() / (~g.yes).sum(), 거짓No=((g.m <= 0) & g.yes).sum() / g.yes.sum(),
                         정확도=((g.m > 0) == g.yes).mean(), AUROC=auc(g.m, g.yes)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="*", default=list(TAGS))
    ap.add_argument("--cot_raw", default="results/cot_long/raw")
    ap.add_argument("--base_raw", default="results/coco2017_custom/raw")
    ap.add_argument("--out", default=os.environ.get("OUT", "results/ext0102/analysis/cot_errors"))
    a = ap.parse_args(argv)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_rows", 300)
    out: list[str] = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        out.append(s)

    T1, T2, T3, T4, dump = [], [], [], [], []
    for tag in a.tags:
        name = NAMES.get(tag, tag)
        Z = CL.load(f"{a.cot_raw}/cotlong_s1_test_Z_{tag}.csv", "long")
        D = CL.load(f"{a.base_raw}/vanilla/coco2017_s1_e1_test_{tag}.csv", "D").loc[Z.index]
        B = pd.read_csv(f"{a.base_raw}/m1/coco2017_s1_m1_agg_test_{tag}.csv").drop_duplicates("qid").set_index("qid").loc[Z.index]
        S = pd.read_csv(f"{a.base_raw}/m1/coco2017_s1_m1_single_test_{tag}.csv")
        assert len(Z) == 800 and (Z.answer == D.answer).all() and (Z.N == D.N).all() and (Z.answer == B.answer).all(), tag
        B["yes"] = B.answer == "Yes"
        T1 += by_n(name, D, Z)
        T2 += yes_items_text(name, Z, dump)
        T3 += lines_vs_single(name, Z, S)
        T4 += baseline_thr0(name, B)
    T1, T2, T3, T4 = (pd.DataFrame(t) for t in (T1, T2, T3, T4))
    say("자유 형식 CoT 의 오류 종류와 사진 줄 판정 (사후 분석, docs/ext_cot_oi_vhs.md 8-6절). COCO test 분할 1 의 All 800문항.")
    say("\n######## 1) N 별 직접 답과 CoT (직접 답: logit 판정, 800문항 모두. CoT: 자연 완료 문항만)")
    say(T1.round(3).to_string(index=False))
    say("\n######## 2) CoT 의 정답 Yes 문항 (자연 완료): 사진 줄에 부정 표현이 있는 문항")
    say(T2.round(3).to_string(index=False))
    say("\n######## 3) 정답 Yes 문항의 사진 줄 (줄이 모두 대응된 문항): 줄당 '없다' 비율과 같은 사진의 단일 사진 판정 (임계값 0)")
    say(T3.round(3).to_string(index=False))
    say("\n######## 4) 사진별 분해 기준선 (min 규칙, 임계값 0), 같은 800문항")
    say(T4.round(3).to_string(index=False))
    os.makedirs(a.out, exist_ok=True)
    for t, f in ((T1, "by_N.csv"), (T2, "yes_items_text.csv"), (T3, "lines_vs_single.csv"), (T4, "baseline_thr0.csv")):
        t.to_csv(Path(a.out, f), index=False)
    Path(a.out, "N8_false_no_lines.txt").write_text("N=8 의 CoT 거짓 No 문항에서 부정 표현이 잡힌 사진 줄 (모든 문항)\n" + "\n".join(dump) + "\n", encoding="utf-8")
    Path(a.out, "report.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
