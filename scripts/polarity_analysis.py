"""극성 2×2 분석과 사전 예측 판정 (docs/polarity_check.md 2–4절, P80–P88). CPU, 레포 루트에서:

    python scripts/polarity_analysis.py [--seeds 1 2 3] [--models …] [--students qwen7b:both qwen7b:both_m2mean]
                                        [--extra <신규 모델 태그 …>] [--raw results/polarity/raw] [--nb 2000]

입력
  - 문항: data/polarity/polarity_s{S}_{main,aux}.jsonl (scripts/make_polarity.py)
  - 새 결과: <raw>/pol_s{S}_{main,aux}_e1_{tag}.csv (바닐라), <raw>/pol_s{S}_main_B_{tag}_{L}.csv (학생)
  - 기존 결과 (All × SA, Any × 한 장 있음): <base_raw>/vanilla/coco2017_s{S}_e1_test_{tag}.csv, <base_raw>/b/…_B_e1_test_{tag}_{L}.csv
  - 사진별 증거: <base_raw>/m1/coco2017_s{S}_m1_single_test_{tag}.csv (학생은 바닐라의 m1)
규약 (실행 전 고정, docs/polarity_check.md 2절)
  - m = logit(Yes) − logit(No), 뒤집지 않는다. AUC = 그 질문의 정답 Yes 대 No.
  - Δ = 최소 쌍에서 m(정답 Yes 쪽) − m(정답 No 쪽). γ = −(log 평균Δ 대 log N 기울기). 평균Δ ≤ 0 인 N 이 있으면 γ 를 내지 않는다.
  - β: 증거는 있음 증거 s (m1). 부정 술어 질문(none, notall)은 m' = −m 으로 뒤집어 맞춘다. 정규화 β = β·sd(s).
    양수 min 쪽, 0 평균, 음수 max 쪽.
  - 칸 판정: 희석 있음 = γ CI 하한 > 0.5 이고 AUC(N=2) − AUC(N=8) ≥ .08 / 희석 없음 = γ CI 상한 < 0.5 이거나 N=8 AUC ≥ .93.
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
from src.agg_analysis import softmin  # noqa: E402
from src.bench_mih import auc  # noqa: E402
from src.data import read_jsonl  # noqa: E402

NAMES = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B", "internvl8b": "InternVL3-8B",
         "llavaov7b": "LLaVA-OV-7B", "both": "b (M2-Min 학생)", "both_m2mean": "M2-Mean 학생"}
MODELS5 = ["qwen3b", "qwen7b", "qwen3vl8b", "internvl8b", "llavaov7b"]
NS = (2, 4, 6, 8)
CELLS = {"all": "All", "notall_a": "NotAll", "any": "Any", "none_a": "None", "notall_b": "NotAll (보조)", "none_b": "None (보조)"}
NEG = ("none_a", "none_b", "notall_a", "notall_b")
_pos = np.logspace(-2, 2, 33)
WIDE = np.concatenate([-_pos[::-1], [0.0], _pos])     # scripts/delta_gamma_beta.py 의 넓힌 격자


def rd(p) -> pd.Series:
    return pd.read_csv(p).drop_duplicates("qid").set_index("qid")["m"].astype(float)


def load_subject(S: int, tag: str, student: str | None, raw: str, base_raw: str, with_aux: bool) -> pd.DataFrame | None:
    """한 대상(모델 또는 학생) × seed 의 모든 문항: qid, qform, set, comp, role, pol_pair, N, cls, image_ids, answer, m."""
    main = pd.DataFrame(read_jsonl(f"data/polarity/polarity_s{S}_main.jsonl"))
    parts = [("main", main)]
    if with_aux:
        parts.append(("aux", pd.DataFrame(read_jsonl(f"data/polarity/polarity_s{S}_aux.jsonl"))))
    rows = []
    for name, Q in parts:
        p = f"{raw}/pol_s{S}_{name}_B_{tag}_{student}.csv" if student else f"{raw}/pol_s{S}_{name}_e1_{tag}.csv"
        if not os.path.exists(p):
            if name == "main":
                return None
            continue
        m = rd(p)
        miss = Q[~Q.qid.isin(m.index)]
        if len(miss):
            raise ValueError(f"{p}: 결과에 없는 문항 {len(miss)}개")
        rows.append(Q.assign(m=m.loc[Q.qid].to_numpy()))
    # 기존 결과가 있는 칸: All × SA (800), Any × 한 장 있음 (400)
    bp = f"{base_raw}/b/coco2017_s{S}_B_e1_test_{tag}_{student}.csv" if student else f"{base_raw}/vanilla/coco2017_s{S}_e1_test_{tag}.csv"
    if not os.path.exists(bp):
        raise FileNotFoundError(f"기존 test 결과가 없음: {bp}")
    mb = rd(bp)
    T = pd.DataFrame(read_jsonl(f"data/splits/coco2017_seed{S}/test.jsonl")).set_index("qid")
    fa = T[T.qtype.str.startswith("forall")]
    cx = fa[fa.qtype == "forall_no"].set_index("pair_id").absent_positions.str[0]
    rows.append(pd.DataFrame(dict(qid=fa.index + "__all", base_qid=fa.index, qform="all", family="forall", role="main", set="SA",
                                  comp=np.where(fa.qtype == "forall_yes", "allP", "oneN"), pol_pair=fa.pair_id.to_numpy(),
                                  decisive_pos=cx.loc[fa.pair_id].to_numpy(), N=fa.N.to_numpy(), cls=fa.cls.to_numpy(),
                                  image_ids=fa.image_ids.to_numpy(), answer=fa.answer.to_numpy(), m=mb.loc[fa.index].to_numpy())))
    ey = T[T.qtype == "exists_yes"]
    rows.append(pd.DataFrame(dict(qid=ey.index + "__any", base_qid=ey.index, qform="any", family="exists", role="main", set="SB",
                                  comp="oneP", pol_pair=ey.index + "__polpair", decisive_pos=ey.present_positions.str[0].to_numpy(),
                                  N=ey.N.to_numpy(), cls=ey.cls.to_numpy(), image_ids=ey.image_ids.to_numpy(),
                                  answer=ey.answer.to_numpy(), m=mb.loc[ey.index].to_numpy())))
    cols = ["qid", "base_qid", "qform", "family", "role", "set", "comp", "pol_pair", "decisive_pos", "N", "cls", "image_ids", "answer", "m"]
    D = pd.concat([r[cols] for r in rows], ignore_index=True)
    D["yes"] = D.answer == "Yes"
    D["seed"] = S
    return D


def pair_delta(c: pd.DataFrame) -> pd.DataFrame:
    """본 칸의 최소 쌍: Δ = m(정답 Yes 쪽) − m(정답 No 쪽)."""
    P = c.pivot_table(index=["seed", "pol_pair", "N"], columns="yes", values="m").dropna()
    return (P[True] - P[False]).rename("delta").reset_index()


def gamma(groups: dict[int, np.ndarray]) -> float:
    mu = np.array([groups[n].mean() for n in NS])
    return float("nan") if (mu <= 0).any() else float(-np.polyfit(np.log(NS), np.log(mu), 1)[0])


def gamma_ci(P: pd.DataFrame, nb: int, rng) -> tuple[float, float, float]:
    groups = {n: P[P.N == n].delta.to_numpy() for n in NS}
    g = gamma(groups)
    bs = np.array([gamma({n: rng.choice(v, len(v)) for n, v in groups.items()}) for _ in range(nb)])
    bs = bs[~np.isnan(bs)]
    if np.isnan(g) or len(bs) < 0.9 * nb:
        return g, float("nan"), float("nan")
    return g, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fit_beta(y: np.ndarray, E: list[np.ndarray], N: np.ndarray) -> dict:
    """y ≈ (N별 절편) + b·A_β(s). R² 최대인 β, 그때의 기울기 부호, 평균(β=0)의 R²."""
    esd = float(np.concatenate(E).std())
    X = np.empty((len(WIDE), len(y)))
    for n in np.unique(N):
        ix = np.flatnonzero(N == n)
        S = np.stack([E[i] for i in ix])
        for j, b in enumerate(WIDE):
            X[j, ix] = softmin(S, b)
    yc = y - pd.Series(y).groupby(N).transform("mean").to_numpy()
    r2, slope = np.empty(len(WIDE)), np.empty(len(WIDE))
    for j in range(len(WIDE)):
        xc = X[j] - pd.Series(X[j]).groupby(N).transform("mean").to_numpy()
        slope[j] = (xc @ yc) / max(xc @ xc, 1e-12)
        r2[j] = 1 - ((yc - slope[j] * xc) ** 2).sum() / max((yc ** 2).sum(), 1e-12)
    j = int(r2.argmax())
    return dict(beta_norm=float(WIDE[j] * esd), slope=float(slope[j]), r2_best=float(r2[j]), r2_mean=float(r2[len(_pos)]), esd=esd)


def verdict(g_lo, g_hi, a2, a8, g) -> str:
    if np.isnan(g):
        return "Δ ≤ 0 (γ 없음)"
    if g_lo > 0.5 and a2 - a8 >= 0.08:
        return "희석 있음"
    if g_hi < 0.5 or a8 >= 0.93:
        return "희석 없음"
    return "중간"


def analyze(D: pd.DataFrame, ev: pd.Series, nb: int, rng) -> tuple[pd.DataFrame, dict]:
    """한 대상의 (seed 합친) 칸별 지표. D: load_subject 를 seed 로 이어 붙인 것."""
    rows = []
    for qf, cell in CELLS.items():
        c = D[(D.qform == qf) & (D.role == "main")]
        if c.empty:
            continue
        per_seed = c.groupby("seed")
        a_all = per_seed.apply(lambda d: auc(d.m, d.yes), include_groups=False).mean()
        a_n = {n: c[c.N == n].groupby("seed").apply(lambda d: auc(d.m, d.yes), include_groups=False).mean() for n in NS}
        P = pair_delta(c)
        g, lo, hi = gamma_ci(P, nb, rng)
        ex = D[(D.qform == qf) & D.comp.isin(["allP", "allN"])]
        a_ex = ex.groupby("seed").apply(lambda d: auc(d.m, d.yes), include_groups=False).mean()
        keys = [[f"{cl.replace(' ', '_')}|{i}" for i in ids] for cl, ids in zip(c.cls, c.image_ids)]
        ok = np.array([all(k in ev.index for k in ks) for ks in keys])
        y = c.m.to_numpy()[ok] * (-1.0 if qf in NEG else 1.0)
        b = fit_beta(y, [ev.loc[ks].to_numpy(float) for ks, o in zip(keys, ok) if o], c.N.to_numpy()[ok])
        pred = c.m > 0
        rows.append(dict(qform=qf, 칸=cell, n=len(c), auc=a_all, **{f"auc_N{n}": a_n[n] for n in NS},
                         **{f"delta_N{n}": P[P.N == n].delta.mean() for n in NS}, gamma=g, gamma_lo=lo, gamma_hi=hi,
                         판정=verdict(lo, hi, a_n[2], a_n[8], g), 극단대조_auc=a_ex, beta_norm=b["beta_norm"], slope=b["slope"],
                         r2_best=b["r2_best"], r2_mean=b["r2_mean"], acc0=float((pred == c.yes).mean()), yes_ratio=float(pred.mean())))
    R = pd.DataFrame(rows).set_index("qform")
    # 같은 SA 문항에서 corr(m_All, −m_NotAll): N별 상관의 평균
    extra = {}
    a = D[(D.qform == "all")].set_index(["seed", "base_qid"])
    b = D[(D.qform == "notall_a") & (D.set == "SA")].set_index(["seed", "base_qid"])
    j = a[["m", "N"]].join(b[["m"]], rsuffix="_notall", how="inner")
    if len(j):
        extra["corr_all_notall"] = float(np.mean([np.corrcoef(g.m, -g.m_notall)[0, 1] for _, g in j.groupby("N")]))
    return R, extra


def pattern(R: pd.DataFrame, aux: bool = False) -> str:
    na, no = ("notall_b", "none_b") if aux else ("notall_a", "none_a")
    if not {"all", "any", na, no} <= set(R.index):
        return "칸 부족"
    v = {k: R.loc[k, "판정"] for k in ("all", "any", na, no)}
    if R.loc[na, "극단대조_auc"] < 0.95 or R.loc[no, "극단대조_auc"] < 0.95:
        return "H-Neg (부정 문형의 극단 대조 미달)"
    if v["all"] == "희석 있음" and v["any"] == "희석 없음":
        if v[na] == "희석 있음" and v[no] == "희석 없음":
            return "H-E"
        if v[na] == "희석 없음" and v[no] == "희석 있음":
            return "H-Q"
        return "H-Mix"
    return "기타 (" + ", ".join(f"{k}={x}" for k, x in v.items()) + ")"


def paired_auc_diff(Da: pd.DataFrame, Db: pd.DataFrame, qf: str, nb: int, rng) -> tuple[float, float, float]:
    """같은 문항에서 AUC(a) − AUC(b). 쌍(pol_pair) 단위 재추출."""
    a = Da[(Da.qform == qf) & (Da.role == "main")].set_index("qid")
    b = Db[(Db.qform == qf) & (Db.role == "main")].set_index("qid").loc[a.index]
    pt = auc(a.m, a.yes) - auc(b.m, b.yes)
    groups = [ix for _, ix in pd.Series(np.arange(len(a)), index=a.pol_pair.to_numpy()).groupby(level=0)]
    idx = [np.asarray(x) for x in groups]
    am, bm, y = a.m.to_numpy(), b.m.to_numpy(), a.yes.to_numpy()
    bs = []
    for _ in range(nb):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        bs.append(auc(am[s], y[s]) - auc(bm[s], y[s]))
    return pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--models", nargs="*", default=MODELS5)
    ap.add_argument("--students", nargs="*", default=["qwen7b:both", "qwen7b:both_m2mean"], help="태그:체크포인트 이름 (seed 1)")
    ap.add_argument("--extra", nargs="*", default=[], help="신규 모델 태그 (seed 1, 5개 모델 판정에는 넣지 않음)")
    ap.add_argument("--raw", default="results/polarity/raw")
    ap.add_argument("--base_raw", default="results/coco2017_custom/raw")
    ap.add_argument("--out", default=os.environ.get("OUT", "results/polarity/analysis"))
    ap.add_argument("--nb", type=int, default=2000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    L: list[str] = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        L.append(s)

    def evidence(tag: str, seeds) -> pd.Series:
        return pd.concat([pd.read_csv(f"{a.base_raw}/m1/coco2017_s{S}_m1_single_test_{tag}.csv").drop_duplicates("key")
                          .set_index("key")["m"] for S in seeds]).groupby(level=0).first()

    pd.set_option("display.width", 250)
    show = ["칸", "auc", "auc_N2", "auc_N8", "gamma", "gamma_lo", "gamma_hi", "판정", "극단대조_auc", "beta_norm", "slope", "acc0", "yes_ratio"]
    res, data, extras, missing = {}, {}, {}, []
    subjects = [(t, None, a.seeds) for t in a.models] + [(*s.split(":"), [1]) for s in a.students if s] + [(t, None, [1]) for t in a.extra]
    for tag, stu, seeds in subjects:
        key = f"{tag}:{stu}" if stu else tag
        parts = [load_subject(S, tag, stu, a.raw, a.base_raw, with_aux=True) for S in seeds]
        if any(p is None for p in parts):
            missing.append(key)
            continue
        D = pd.concat(parts, ignore_index=True)
        R, ex = analyze(D, evidence(tag, seeds), a.nb, rng)
        res[key], data[key], extras[key] = R, D, ex
        R.assign(대상=key).to_csv(f"{a.out}/cells_{key.replace(':', '_')}.csv")
        say(f"\n######## {NAMES.get(tag, tag)}{' · ' + NAMES.get(stu, stu) if stu else ''}  (seed {seeds}, 문항 {len(D):,})")
        say(R[show].round(3).to_string())
        say(f"패턴 (주 문형): {pattern(R)}" + (f" | 보조 문형: {pattern(R, aux=True)}" if "none_b" in R.index else "")
            + (f" | corr(m_All, −m_NotAll) {ex['corr_all_notall']:.2f}" if "corr_all_notall" in ex else ""))
    if missing:
        say("\n결과 파일이 없는 대상:", ", ".join(missing))

    five = [t for t in a.models if t in res]
    say(f"\n######## 사전 예측 판정 (주 문형, 모델 {len(five)}개)")
    if len(five) < len(a.models):
        say("모델이 모자라 판정하지 않는다.")
    else:
        def ok(b):
            return "맞음" if b else "틀림"
        n5 = len(five)
        gap = {t: min(res[t].loc["any", "auc_N8"], res[t].loc["none_a", "auc_N8"])
               - max(res[t].loc["all", "auc_N8"], res[t].loc["notall_a", "auc_N8"]) for t in five}
        say(f"P80 N=8 에서 min(Any, None) − max(All, NotAll) ≥ .05: {sum(v >= .05 for v in gap.values())}/{n5} (기준 4) ->",
            ok(sum(v >= .05 for v in gap.values()) >= 4), {t: round(v, 3) for t, v in gap.items()})
        four = [t for t in five if t != "qwen3vl8b"]
        k = sum(res[t].loc["notall_a", "판정"] == "희석 있음" for t in four)
        say(f"P81 NotAll 이 '희석 있음' (Qwen3-VL 제외 {len(four)}개): {k}/{len(four)} (기준 3) ->", ok(k >= 3))
        k = sum(res[t].loc["none_a", "판정"] == "희석 없음" for t in five)
        say(f"P82 None 이 '희석 없음': {k}/{n5} (기준 4) ->", ok(k >= 4))
        d = {t: res[t].loc["notall_a", "auc"] - res[t].loc["all", "auc"] for t in five}
        k = sum(0 <= v < .15 for v in d.values())
        say(f"P83 0 ≤ AUC(NotAll) − AUC(All) < .15: {k}/{n5} (기준 4) ->", ok(k >= 4), {t: round(v, 3) for t, v in d.items()})
        k1 = sum(res[t].loc["none_a", "beta_norm"] < -1 for t in five)
        k2 = sum(res[t].loc["notall_a", "beta_norm"] < 1 for t in five)
        say(f"P84 None 의 정규화 β < −1: {k1}/{n5}, NotAll 의 정규화 β < +1: {k2}/{n5} (각 기준 4) ->", ok(k1 >= 4 and k2 >= 4))
        cells = [res[t].loc[q, "극단대조_auc"] >= .95 for t in five for q in ("all", "any", "none_a", "notall_a")]
        say(f"P85 극단 대조 AUC ≥ .95: {sum(cells)}/{len(cells)} (기준 18) ->", ok(sum(cells) >= 18))
        if all("none_b" in res[t].index for t in five):
            def a8(t, qf):   # 보조 문형은 seed 1 에만 있으므로 네 칸 모두 seed 1 의 N=8 AUC 로 비교한다
                c = data[t][(data[t].qform == qf) & (data[t].role == "main") & (data[t].N == 8) & (data[t].seed == 1)]
                return auc(c.m, c.yes)
            g2 = {t: min(a8(t, "any"), a8(t, "none_b")) - max(a8(t, "all"), a8(t, "notall_b")) for t in five}
            say(f"P86 보조 문형에서도 P80 의 순서 (seed 1, 차이 ≥ .05): {sum(v >= .05 for v in g2.values())}/{n5} (기준 4) ->",
                ok(sum(v >= .05 for v in g2.values()) >= 4), {t: round(v, 3) for t, v in g2.items()})
        else:
            say("P86 보조 문형 결과 없음")
        k = sum(extras[t].get("corr_all_notall", -1) >= .5 for t in five)
        say(f"P87 corr(m_All, −m_NotAll) ≥ .5: {k}/{n5} (기준 3) ->", ok(k >= 3))
        say("가설 패턴:", {t: pattern(res[t]) for t in five})
        pats = pd.Series([pattern(res[t]) for t in five]).value_counts()
        say("채택:", pats.index[0] if pats.iloc[0] >= 4 else "5개 중 4개 이상이 같은 패턴이 아님 -> 모델별로 보고")
    stu = [x for x in a.students if x and x in res and x.split(":")[0] in data]
    out = {}
    for x in stu:   # 학생 − 같은 모델의 바닐라, seed 1, NotAll 주 문형
        tag, ck = x.split(":")
        out[ck] = paired_auc_diff(data[x], data[tag][data[tag].seed == 1], "notall_a", a.nb, rng)
        say(f"P88 NotAll AUC, {NAMES.get(ck, ck)} − 바닐라 ({NAMES.get(tag, tag)}, seed 1): "
            f"{out[ck][0]:+.3f} [{out[ck][1]:+.3f}, {out[ck][2]:+.3f}]")
    if {"both", "both_m2mean"} <= set(out):
        say("P88 b 는 CI 하한 > 0, M2-Mean 학생은 아님 ->", "맞음" if out["both"][1] > 0 and not out["both_m2mean"][1] > 0 else "틀림")
    Path(a.out, "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    json.dump({k: v for k, v in extras.items()}, open(f"{a.out}/extras.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
