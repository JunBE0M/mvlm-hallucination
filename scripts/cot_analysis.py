"""단계별 추론 대조 분석과 사전 예측 판정 (docs/cot_prompt_control.md 8·9절: P24–P28, P94–P96, P101–P102). CPU, 레포 루트에서:

    python scripts/cot_analysis.py [--seed 1] [--main qwen7b] [--others qwen3b internvl8b] [--r_models …] [--nb 2000]

입력
  - results/cot/raw/cot_s{S}_{split}_{조건}_{tag}.csv   (src.cot_eval. split = test | test_extN, 조건 = R Z S SR SL O F)
  - D (직접 답): <base_raw>/vanilla/coco2017_s{S}_e1_{split}_{tag}.csv (기존 결과)
  - m1 상한: <base_raw>/m1/coco2017_s{S}_m1_agg_test_{tag}.csv
지표
  - 점수 m 으로 ∀·∃ AUC, 최소 쌍의 Δ 와 γ (N = 2–8, 큰 N 결과가 있으면 2–14). 생성 답으로 정확도.
  - 일치율 = (m > 0) 과 생성 답이 같은 비율. 집계 일치율 = 생성 답이 자기 판정 줄의 AND(∀)·OR(∃) 와 같은 비율 (형식이 맞는 응답).
  - ∀ 오류 분해: 판정 줄이 틀린 오류 / 판정은 맞는데 최종 답이 틀린 오류 / 형식 실패.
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
from src.bench_mih import auc  # noqa: E402

NAMES = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B", "internvl8b": "InternVL3-8B",
         "llavaov7b": "LLaVA-OV-7B"}
CONDS = ["D", "R", "Z", "S", "SR", "SL", "O", "F"]


def load(tag, S, split, cond, raw, base_raw) -> pd.DataFrame | None:
    p = f"{base_raw}/vanilla/coco2017_s{S}_e1_{split}_{tag}.csv" if cond == "D" else f"{raw}/cot_s{S}_{split}_{cond}_{tag}.csv"
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p).drop_duplicates("qid").set_index("qid")
    d["yes"] = d.answer == "Yes"
    d["family"] = d.qtype.str.split("_").str[0]
    if cond == "D":
        d["gen_answer"] = np.where(d.m > 0, "Yes", "No")      # 직접 답: 임계값 0 판정
    return d


def gamma_groups(d: pd.DataFrame) -> dict[int, np.ndarray]:
    f = d[d.family == "forall"]
    P = f.pivot_table(index=["pair_id", "N"], columns="yes", values="m").dropna()
    dl = (P[True] - P[False]).reset_index(name="delta")
    return {int(n): g.delta.to_numpy() for n, g in dl.groupby("N")}


def gamma(groups, Ns) -> float:
    mu = np.array([groups[n].mean() for n in Ns])
    return float("nan") if (mu <= 0).any() else float(-np.polyfit(np.log(Ns), np.log(mu), 1)[0])


def pair_arrays(dfs: list[pd.DataFrame]):
    """∀ 최소 쌍을 표마다 같은 순서로: N[P], [(정답 Yes 쪽 m[P], 정답 No 쪽 m[P]) …]. 모든 표에 있는 쌍만 쓴다."""
    piv = [d[d.family == "forall"].pivot_table(index=["pair_id", "N"], columns="yes", values="m").dropna() for d in dfs]
    idx = piv[0].index
    for x in piv[1:]:
        idx = idx.intersection(x.index)
    return idx.get_level_values("N").to_numpy(), [(x.loc[idx][True].to_numpy(), x.loc[idx][False].to_numpy()) for x in piv]


def auc_pairs(my, mn) -> float:
    return auc(np.r_[my, mn], np.r_[np.ones(len(my), bool), np.zeros(len(mn), bool)])


def gamma_pairs(my, mn, N) -> float:
    Ns = np.unique(N)
    mu = np.array([(my[N == n] - mn[N == n]).mean() for n in Ns])
    return float("nan") if (mu <= 0).any() else float(-np.polyfit(np.log(Ns), np.log(mu), 1)[0])


def boot_pairs(dfs: list[pd.DataFrame], stat, nb, rng) -> tuple[float, float, float]:
    """쌍(pair_id) 단위 재추출. stat([(my, mn) …], N) -> 값. 반환: 점추정, CI 하한, 상한."""
    N, arrs = pair_arrays(dfs)
    bs = []
    for _ in range(nb):
        s = rng.integers(0, len(N), len(N))
        bs.append(stat([(a[s], b[s]) for a, b in arrs], N[s]))
    return (stat(arrs, N), *ci(np.array(bs, float)))


def ci(v):
    v = v[~np.isnan(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (float("nan"),) * 2


def summarize(d: pd.DataFrame, cond: str) -> dict:
    fa, ex = d[d.family == "forall"], d[d.family == "exists"]
    g = gamma_groups(d)
    Ns = sorted(g)
    row = dict(n=len(d), auc_forall=auc(fa.m, fa.yes), auc_exists=auc(ex.m, ex.yes) if len(ex) else float("nan"),
               gamma=gamma(g, Ns) if len(Ns) >= 2 else float("nan"),
               **{f"auc_N{n}": auc(fa[fa.N == n].m, fa[fa.N == n].yes) for n in sorted(fa.N.unique())})
    has = d.gen_answer.notna()
    row["생성답_정확도_forall"] = float((fa.gen_answer[has.loc[fa.index]] == fa.answer[has.loc[fa.index]]).mean()) if has.loc[fa.index].any() else float("nan")
    row["logit_정확도_forall"] = float(((fa.m > 0) == fa.yes).mean())
    row["일치율"] = float(((d.m[has] > 0) == (d.gen_answer[has] == "Yes")).mean()) if has.any() else float("nan")
    if "format_fail" in d:
        row["형식실패"] = float(d.format_fail.fillna(0).mean())
        row["생성토큰"] = float(d.n_gen_tokens.mean())
        row["초/문항"] = float(d.sec.mean())
    if cond in ("S", "SR", "SL"):
        okf = d.verdict_format_ok == 1
        row["판정형식_맞음"] = float(okf.mean())
        row["판정적중"] = float(d.verdict_acc.mean())
        both = okf & has
        row["집계일치율"] = float((d.gen_answer[both] == d.implied_answer[both]).mean()) if both.any() else float("nan")
        for n in sorted(d.N.unique()):
            row[f"판정적중_N{n}"] = float(d[d.N == n].verdict_acc.mean())
        err = fa[has.loc[fa.index] & (fa.gen_answer != fa.answer)]
        if len(err):
            truth = [json.dumps([k in set(json.loads(p) if isinstance(p, str) else p) for k in range(n)])
                     for p, n in zip(err.present_positions, err.N)]
            vwrong = (err.verdicts != truth) & (err.verdict_format_ok == 1)
            row.update(오류수=len(err), 오류_판정틀림=float(vwrong.mean()), 오류_형식실패=float((err.verdict_format_ok != 1).mean()),
                       오류_집계틀림=float(((err.verdicts == truth) & (err.verdict_format_ok == 1)).mean()))
    if cond == "F":
        row["글을_따름"] = float((d.gen_answer[has] == d.text_answer[has]).mean())
        row["글을_따름_logit"] = float(((d.m > 0) == (d.text_answer == "Yes")).mean())
    if cond == "Z" and "z_last_answer" in d:
        z = d.z_last_answer.notna()
        row["한번에쓴답_정확도_forall"] = float((fa.z_last_answer[z.loc[fa.index]] == fa.answer[z.loc[fa.index]]).mean()) if z.loc[fa.index].any() else float("nan")
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--main", default="qwen7b")
    ap.add_argument("--others", nargs="*", default=["qwen3b", "internvl8b"])
    ap.add_argument("--r_models", nargs="*", default=["qwen3b", "qwen7b", "qwen3vl8b", "internvl8b", "llavaov7b"])
    ap.add_argument("--raw", default="results/cot/raw")
    ap.add_argument("--base_raw", default="results/coco2017_custom/raw")
    ap.add_argument("--out", default=os.environ.get("OUT", "results/cot/analysis"))
    ap.add_argument("--nb", type=int, default=2000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    S = a.seed
    L: list[str] = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        L.append(s)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 60)
    data, rows = {}, []
    for tag in dict.fromkeys([a.main, *a.others, *a.r_models]):
        for split in ("test", "test_extN"):
            for cond in CONDS:
                d = load(tag, S, split, cond, a.raw, a.base_raw)
                if d is None or (cond == "D" and not any(os.path.exists(f"{a.raw}/cot_s{S}_{split}_{c}_{tag}.csv") for c in CONDS[1:])):
                    continue
                data[(tag, split, cond)] = d
                rows.append(dict(model=tag, split=split, cond=cond, **summarize(d, cond)))
    if not rows:
        say("결과 파일이 없다.")
        return
    T = pd.DataFrame(rows)
    T.to_csv(f"{a.out}/summary.csv", index=False)
    for (tag, split), g in T.groupby(["model", "split"], sort=False):
        say(f"\n######## {NAMES.get(tag, tag)} · {split}")
        say(g.drop(columns=["model", "split"]).dropna(axis=1, how="all").set_index("cond").round(3).T.to_string())

    def get(tag, cond, split="test"):
        return data.get((tag, split, cond))

    def row(tag, cond, split="test"):
        r = T[(T.model == tag) & (T.split == split) & (T.cond == cond)]
        return r.iloc[0] if len(r) else None

    def both_splits(tag, cond):   # test + 큰 N (있으면) 을 이어 붙여 N = 2–14 의 γ 를 낸다
        ds = [get(tag, cond, sp) for sp in ("test", "test_extN")]
        return pd.concat([d for d in ds if d is not None]) if ds[0] is not None else None

    ok = lambda b: "맞음" if b else "틀림"  # noqa: E731
    M = a.main
    say(f"\n######## 사전 예측 판정 (주 모델 {NAMES.get(M, M)})")
    O = both_splits(M, "O")
    if O is not None:
        fa = O[O.family == "forall"]
        acc = fa.groupby("N").apply(lambda g: float(((g.m > 0) == g.yes).mean()), include_groups=False)
        say(f"P24 O 의 ∀ 정확도(임계값 0) 가 모든 N 에서 95% 이상: 최저 {acc.min():.3f} (N={int(acc.idxmin())}) ->", ok(acc.min() >= .95),
            acc.round(3).to_dict())
    r = row(M, "S")
    if r is not None:
        say(f"P25 S 의 집계 일치율 ≥ 90%: {r['집계일치율']:.3f} ->", ok(r["집계일치율"] >= .90))
        Sd, Dd = both_splits(M, "S"), both_splits(M, "D")
        if Dd is not None:
            dg, lo, hi = boot_pairs([Sd, Dd[Dd.index.isin(Sd.index)]], lambda A, N: gamma_pairs(*A[0], N) - gamma_pairs(*A[1], N), a.nb, rng)
            m1p = f"{a.base_raw}/m1/coco2017_s{S}_m1_agg_test_{M}.csv"
            msg = f"P26 γ(S) − γ(D) = {dg:+.2f} [{lo:+.2f}, {hi:+.2f}] (CI 상한 < 0 이어야 함)"
            good = hi < 0
            if os.path.exists(m1p):
                m1 = pd.read_csv(m1p).drop_duplicates("qid").set_index("qid")
                st = get(M, "S")
                st = st[st.family == "forall"]
                u = st.assign(m=m1.m.loc[st.index].to_numpy())
                da, lo2, hi2 = boot_pairs([st, u], lambda A, N: auc_pairs(*A[0]) - auc_pairs(*A[1]), a.nb, rng)
                msg += f", ∀ AUC(S) − AUC(m1 상한) = {da:+.3f} [{lo2:+.3f}, {hi2:+.3f}] (CI 상한 < 0 이어야 함)"
                good &= hi2 < 0
            say(msg, "->", ok(good))
        if "오류수" in r and not pd.isna(r.get("오류수")):
            dec = r["판정적중_N8"] < r["판정적중_N2"]
            say(f"P27 S 의 ∀ 오류 {int(r['오류수'])}개 중 판정 오류 {r['오류_판정틀림']:.2f} (절반 이상이어야 함), "
                f"판정 적중 N=2 {r['판정적중_N2']:.3f} → N=8 {r['판정적중_N8']:.3f} (낮아져야 함) ->", ok(r["오류_판정틀림"] >= .5 and dec))
        say(f"P94 일치율 ≥ 98%: S {r['일치율']:.3f}" + (f", O {row(M, 'O')['일치율']:.3f}" if row(M, "O") is not None else "") + " ->",
            ok(r["일치율"] >= .98 and (row(M, "O") is None or row(M, "O")["일치율"] >= .98)))
    r = row(M, "F")
    if r is not None:
        say(f"P28 F 에서 최종 답이 글을 따르는 비율 ≥ 80%: 생성 답 {r['글을_따름']:.3f}, logit 판정 {r['글을_따름_logit']:.3f} ->", ok(r["글을_따름"] >= .80))
    Zd, Sd, Dd = get(M, "Z"), get(M, "S"), get(M, "D")
    if Zd is not None and Sd is not None:
        dz, lo, hi = boot_pairs([Zd, Sd[Sd.index.isin(Zd.index)]], lambda A, N: auc_pairs(*A[0]) - auc_pairs(*A[1]), a.nb, rng)
        zacc, dacc = row(M, "Z").get("한번에쓴답_정확도_forall", float("nan")), row(M, "D")["logit_정확도_forall"] if row(M, "D") is not None else float("nan")
        say(f"P95 ∀ AUC(Z) − AUC(S) = {dz:+.3f} [{lo:+.3f}, {hi:+.3f}] (CI 상한 < 0), Z 의 한 번에 쓴 답 정확도 {zacc:.3f} > 바닐라 {dacc:.3f} ->",
            ok(hi < 0 and zacc > dacc))
    if a.others:
        res = {}
        for t in a.others:
            o, s, d = get(t, "O"), get(t, "S"), get(t, "D")
            if o is None or s is None or d is None:
                res[t] = None
                continue
            fo = o[o.family == "forall"]
            acc = fo.groupby("N").apply(lambda g: float(((g.m > 0) == g.yes).mean()), include_groups=False)
            gs, gd = gamma_groups(s), gamma_groups(d[d.index.isin(s.index)])
            res[t] = (float(acc.min()), gamma(gs, sorted(gs)), gamma(gd, sorted(gd)))
        if None in res.values():
            say("P96 판정 불가 (결과 없음):", [t for t, v in res.items() if v is None])
        else:
            say("P96 다른 모델에서도 O ≥ 95% 이고 γ(S) < γ(D): " + ", ".join(f"{NAMES.get(t, t)} O 최저 {v[0]:.3f}, γ {v[1]:.2f} 대 {v[2]:.2f}" for t, v in res.items()),
                "->", ok(all(v[0] >= .95 and v[1] < v[2] for v in res.values())))
    res = {}
    for t in a.r_models:
        rr, dd = row(t, "R"), None
        d0 = load(t, S, "test", "D", a.raw, a.base_raw)
        if rr is None or d0 is None:
            continue
        g0 = gamma_groups(d0)
        fa0 = d0[d0.family == "forall"]
        res[t] = (rr["auc_forall"] - auc(fa0.m, fa0.yes), rr["gamma"] - gamma(g0, sorted(g0)))
    if len(res) == len(a.r_models):
        k = sum(v[0] <= .05 and abs(v[1]) <= .3 for v in res.values())
        say(f"P101 R 의 ∀ AUC 가 D 보다 +.05 넘게 높지 않고 γ 가 0.3 이내: {k}/{len(res)} (기준 4) ->", ok(k >= 4),
            {t: (round(v[0], 3), round(v[1], 2)) for t, v in res.items()})
    else:
        say(f"P101 판정 불가: R 결과가 있는 모델 {len(res)}/{len(a.r_models)}")
    if row(M, "SR") is not None and row(M, "S") is not None:
        d = row(M, "SR")["auc_forall"] - row(M, "S")["auc_forall"]
        say(f"P102 ∀ AUC(S+R) − AUC(S) = {d:+.3f} (.02 이내) ->", ok(abs(d) <= .02))
    Path(a.out, "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
