"""위치 편향 정리 (docs/position_check.md, P143–P149). CPU, 레포 루트에서:
  POSITION_COMMITTED=1 python scripts/position_analysis.py run results/coco2017_custom/analysis/position

기존 코드는 바꾸지 않는다. 자리 구간은 strength_match.pos_bin (앞 = 0, 뒤 = N−1, 가운데 = 나머지), AUC 는 strength_match.auc.
"""
import glob
import json
import os
import re
import subprocess as sp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from strength_match import auc, pos_bin  # noqa: E402

MODELS = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B", "internvl8b": "InternVL3-8B",
          "llavaov7b": "LLaVA-OV-7B", "gemma4": "Gemma 4 12B", "idefics3": "Idefics3-8B"}
STUDENTS = ("qwen7b", "qwen3b", "internvl8b")
SEEDS = (1, 2, 3)
NS = (2, 4, 6, 8)
BINS = ("앞", "가운데", "뒤")
BIN_NS = {"앞": (2, 4, 6, 8), "가운데": (4, 6, 8), "뒤": (2, 4, 6, 8)}
R = "results/coco2017_custom/raw"
NB = int(os.environ.get("NB", 2000))
TRACK = ["docs/position_check.md", "scripts/position_analysis.py"]
FROZEN = ("## 4. 사전 예측", "## 6. 비용")


def rd(p):
    return pd.read_csv(p).drop_duplicates("qid").set_index("qid")["m"].astype(float)


def load(tag, student=None):
    """∀ 최소 쌍 (Δ, 반례 자리) 과 ∃ 문항 (있음 자리, m). seed 3개 합침"""
    P, E = [], []
    for S in SEEDS:
        T = pd.DataFrame([json.loads(l) for l in open(f"data/splits/coco2017_seed{S}/test.jsonl")])
        m = rd(f"{R}/b/coco2017_s{S}_B_e1_test_{tag}_{student}.csv" if student else f"{R}/vanilla/coco2017_s{S}_e1_test_{tag}.csv")
        if (~T.qid.isin(m.index)).any():
            raise SystemExit(f"{tag} {student} s{S}: 결과에 없는 문항")
        T["m"] = m.loc[T.qid].to_numpy()
        y = T[T.qtype == "forall_yes"].set_index("pair_id")
        n = T[T.qtype == "forall_no"].set_index("pair_id").loc[y.index]
        P.append(pd.DataFrame(dict(seed=S, pair=y.index, cls=y.cls.to_numpy(), N=y.N.to_numpy(), m_yes=y.m.to_numpy(),
                                   m_no=n.m.to_numpy(), pos=n.absent_positions.str[0].to_numpy())))
        e = T[T.qtype.str.startswith("exists")]
        E.append(pd.DataFrame(dict(seed=S, N=e.N.to_numpy(), yes=(e.qtype == "exists_yes").to_numpy(), m=e.m.to_numpy(),
                                   pos=[p[0] if len(p) else -1 for p in e.present_positions])))
    P, E = pd.concat(P, ignore_index=True), pd.concat(E, ignore_index=True)
    P["delta"] = P.m_yes - P.m_no
    P["bin"] = [pos_bin(p, n) for p, n in zip(P.pos, P.N)]
    E["bin"] = [pos_bin(p, n) if p >= 0 else "" for p, n in zip(E.pos, E.N)]
    return P, E


def gamma(mu):
    Ns = sorted(mu)
    v = np.array([mu[n] for n in Ns])
    return np.nan if (v <= 0).any() or len(Ns) < 2 else float(-np.polyfit(np.log(Ns), np.log(v), 1)[0])


def gamma_ci(P, Ns, rng, by_class=False):
    """P: 한 구간의 쌍. 반환 (γ, 하한, 상한). 쌍 재추출은 N 안에서, 클래스 재추출은 클래스를 다시 뽑는다"""
    P = P[P.N.isin(Ns)]
    dl, Nv, cl = P.delta.to_numpy(), P.N.to_numpy(), P.cls.to_numpy()
    g = gamma({n: dl[Nv == n].mean() for n in Ns})
    bs = []
    if by_class:
        classes = np.unique(cl)
        gi = {c: np.flatnonzero(cl == c) for c in classes}
        for _ in range(NB):
            s = np.concatenate([gi[c] for c in rng.choice(classes, len(classes))])
            if all((Nv[s] == n).sum() >= 3 for n in Ns):
                bs.append(gamma({n: dl[s][Nv[s] == n].mean() for n in Ns}))
    else:
        ix = {n: np.flatnonzero(Nv == n) for n in Ns}
        for _ in range(NB):
            bs.append(gamma({n: dl[rng.choice(ix[n], len(ix[n]))].mean() for n in Ns}))
    bs = np.array(bs, dtype=float)
    ok = bs[~np.isnan(bs)]
    if len(ok) < 0.9 * NB:
        return g, np.nan, np.nan
    return g, *np.percentile(ok, [2.5, 97.5])


def mean_ci(x, rng):
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(NB)]
    return x.mean(), *np.percentile(bs, [2.5, 97.5])


def cell_fit(cells, models):
    """log 평균Δ = a_모델 − γ log N + c_구간 (가중 최소제곱). cells: model, bin, N, mean, n. 반환 γ, c (앞 기준)"""
    c = cells[(cells["mean"] > 0) & cells.model.isin(models)]
    X = [np.log(c.N.to_numpy())]
    X += [(c.model == m).to_numpy(float) for m in models]
    X += [(c.bin == b).to_numpy(float) for b in BINS[1:]]
    X = np.column_stack(X)
    w = np.sqrt(c.n.to_numpy(float))
    coef, *_ = np.linalg.lstsq(X * w[:, None], np.log(c["mean"].to_numpy()) * w, rcond=None)
    cb = {"앞": 0.0, "가운데": coef[-2], "뒤": coef[-1]}
    return -coef[0], cb


def cells_of(Ps, idx=None):
    rows = []
    for t, P in Ps.items():
        d = P if idx is None else P.iloc[idx[t]]
        for (b, n), g in d.groupby(["bin", "N"]):
            rows.append(dict(model=t, bin=b, N=n, mean=g.delta.mean(), n=len(g)))
    return pd.DataFrame(rows)


def effect(cells, models):
    g, cb = cell_fit(cells, models)
    return g * np.log(4) - (max(cb.values()) - min(cb.values())), g, cb


def boot_effect(Ps, models, rng):
    """모델 × N × 구간 안에서 쌍을 다시 뽑아 (N 효과 − 자리 효과) 의 CI"""
    groups = {t: [np.flatnonzero(((P.bin == b) & (P.N == n)).to_numpy()) for b in BINS for n in NS] for t, P in Ps.items()}
    out = []
    for _ in range(NB):
        idx = {t: np.concatenate([rng.choice(g, len(g)) for g in groups[t] if len(g)]) for t in models}
        out.append(effect(cells_of({t: Ps[t] for t in models}, idx), models)[0])
    return np.percentile(out, [2.5, 97.5])


def bign_scan():
    """questions_bigN (N=12/16) 을 쓴 파일 목록과 test_extN 대체 가능성"""
    rows = []
    for f in sorted(glob.glob("results/**/*.csv", recursive=True)):
        if "/raw/" in f:
            continue
        try:
            d = pd.read_csv(f, nrows=200000)
        except Exception:
            continue
        if "N" in d.columns and pd.api.types.is_numeric_dtype(d["N"]) and d["N"].isin([12, 16]).any():
            Nset = sorted(int(x) for x in d["N"].dropna().unique())
            rows.append(dict(file=f, kind="표(csv)", Ns=Nset, has16=16 in Nset))
    for pat in ("docs/*.md", "scripts/*.py", "src/*.py", "EXPERIMENTS.md", "README.md"):
        for f in sorted(glob.glob(pat)):
            txt = open(f, errors="ignore").read()
            if re.search(r"bigN|questions_big", txt):
                rows.append(dict(file=f, kind="문서·코드", Ns=[], has16=bool(re.search(r"N\s*=\s*16|N=12/16|12/16", txt))))
    for f in sorted(glob.glob("results/figs/*.png")):
        stem = os.path.basename(f).lower()
        if "bign" in stem or "n16" in stem or "n12" in stem:
            rows.append(dict(file=f, kind="그림", Ns=[], has16=True))
    D = pd.DataFrame(rows)
    if len(D):
        D["대체"] = np.where(D.has16, "부분 (test_extN 은 N=10·12·14. N=16 칸은 대체 불가, N=12 는 대체 가능)",
                           "가능 (N=12 → test_extN N=12, 자리 무작위)")
    return D


def verify_commit():
    def g(*a):
        return sp.run(["git", *a], capture_output=True, text=True)

    for f in TRACK:
        if g("ls-files", "--error-unmatch", f).returncode:
            raise SystemExit(f"git 이 추적하지 않음: {f}")
    if g("diff", "--quiet", "HEAD", "--", *TRACK).returncode:
        raise SystemExit("커밋 뒤에 바뀐 파일이 있음")
    first = g("log", "--diff-filter=A", "--format=%H", "--", TRACK[0]).stdout.split()[-1]

    def part(t):
        return t.split(FROZEN[0], 1)[1].split(FROZEN[1], 1)[0]

    return dict(first=first, same=part(g("show", f"{first}:{TRACK[0]}").stdout) == part(open(TRACK[0]).read()),
                remote=g("branch", "-r", "--contains", first).stdout.strip() or "없음 (push 전)")


def run(out):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(1)
    L = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        L.append(s)

    vc = verify_commit()
    say(f"예측 커밋 {vc['first'][:7]} (원격: {vc['remote']}), 4–5절이 그 커밋과 같음: {vc['same']}")
    if not vc["same"]:
        raise SystemExit("예측 절이 바뀜")
    Ps, Es = {}, {}
    for t in MODELS:
        Ps[t], Es[t] = load(t)
    # 적격 모델
    elig, tot = [], {}
    for t, P in Ps.items():
        tot[t] = gamma_ci(P.assign(bin="all"), NS, rng)
        if tot[t][1] > 0.5:
            elig.append(t)
    say("\n######## 전체 ∀ γ [95% CI] 와 적격 모델 (CI 하한 > 0.5)")
    for t in MODELS:
        say(f"  {MODELS[t]:15s} {tot[t][0]:.2f} [{tot[t][1]:.2f}, {tot[t][2]:.2f}] {'적격' if t in elig else '제외'}")
    # A
    say("\n######## A. 자리 구간별 평균 Δ [95% CI] (N = 2 / 4 / 6 / 8), 쌍 수, Δ(8)/Δ(2) (가운데는 Δ(8)/Δ(4))")
    arow = []
    for t, P in Ps.items():
        for b in BINS:
            r = dict(model=MODELS[t], tag=t, bin=b)
            parts = []
            for n in NS:
                x = P[(P.bin == b) & (P.N == n)].delta.to_numpy()
                mu, lo, hi = mean_ci(x, rng)
                r.update({f"d{n}": mu, f"d{n}_lo": lo, f"d{n}_hi": hi, f"n{n}": len(x)})
                parts.append("—" if len(x) == 0 else f"{mu:.2f} [{lo:.2f}, {hi:.2f}] ({len(x)})")
            r["ratio"] = r["d8"] / (r["d4"] if b == "가운데" else r["d2"])
            arow.append(r)
            say(f"  {MODELS[t]:15s} {b:3s} " + " | ".join(parts) + f" | 비 {r['ratio']:.2f}")
    A = pd.DataFrame(arow)
    A.to_csv(f"{out}/A_bin_delta.csv", index=False)
    say("\n  N=8 자리 0–7 평균 Δ (쌍 수)")
    prow = []
    for t, P in Ps.items():
        d = P[P.N == 8]
        cells = []
        for p in range(8):
            x = d[d.pos == p].delta.to_numpy()
            mu, lo, hi = mean_ci(x, rng)
            prow.append(dict(model=MODELS[t], pos=p, mean=mu, lo=lo, hi=hi, n=len(x)))
            cells.append(f"{mu:.2f} ({len(x)})")
        say(f"  {MODELS[t]:15s} " + " ".join(cells))
    pd.DataFrame(prow).to_csv(f"{out}/A_pos8_delta.csv", index=False)
    # B
    say("\n######## B. 자리 구간별 γ [쌍 재추출 CI] (클래스 재추출 CI). 앞·뒤 N=2–8, 가운데 N=4–8. 괄호 밖 오른쪽: 세 구간 모두 N=4–8")
    brow = []
    for t, P in Ps.items():
        parts = []
        for b in BINS:
            g, lo, hi = gamma_ci(P[P.bin == b], BIN_NS[b], rng)
            _, clo, chi = gamma_ci(P[P.bin == b], BIN_NS[b], rng, by_class=True)
            g48, lo48, hi48 = gamma_ci(P[P.bin == b], (4, 6, 8), rng)
            brow.append(dict(model=MODELS[t], tag=t, bin=b, g=g, lo=lo, hi=hi, clo=clo, chi=chi, g48=g48, lo48=lo48, hi48=hi48))
            parts.append(f"{b} {g:.2f} [{lo:.2f}, {hi:.2f}] ({clo:.2f}, {chi:.2f}) / N4–8 {g48:.2f} [{lo48:.2f}, {hi48:.2f}]")
        say(f"  {MODELS[t]:15s} " + " | ".join(parts))
    B = pd.DataFrame(brow)
    B.to_csv(f"{out}/B_bin_gamma.csv", index=False)
    # C
    say("\n######## C. 회귀 log 평균Δ = a_모델 − γ log N + c_구간. N 효과 = γ·log 4, 자리 효과 = max c − min c")
    C0 = cells_of(Ps)
    eff, g, cb = effect(C0, elig)
    lo, hi = boot_effect(Ps, elig, rng)
    say(f"  적격 모델 합침 ({len(elig)}개): γ {g:.2f}, N 효과 {g * np.log(4):.2f}, c 가운데 {cb['가운데']:+.2f} 뒤 {cb['뒤']:+.2f} "
        f"(앞 기준), 자리 효과 {max(cb.values()) - min(cb.values()):.2f} | 차이 {eff:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    crow = [dict(model="합침", g=g, n_eff=g * np.log(4), c_mid=cb["가운데"], c_back=cb["뒤"], diff=eff, lo=lo, hi=hi)]
    for t in MODELS:
        e1, g1, c1 = effect(C0, [t])
        crow.append(dict(model=MODELS[t], tag=t, g=g1, n_eff=g1 * np.log(4), c_mid=c1["가운데"], c_back=c1["뒤"], diff=e1))
        say(f"  {MODELS[t]:15s} γ {g1:.2f}, N 효과 {g1 * np.log(4):.2f}, c 가운데 {c1['가운데']:+.2f} 뒤 {c1['뒤']:+.2f}, 차이 {e1:+.2f}")
    Ct = pd.DataFrame(crow)
    Ct.to_csv(f"{out}/C_regression.csv", index=False)
    # D
    say("\n######## D. ∃ 대 ∀ 의 자리 효과 (AUC). ∃: N=8 '있음' 구간별 AUC (보조: N=4–8 합침), ∀: N=8 반례 구간별 AUC, ∀ AUC 하락 N=2 → 8")
    drow = []
    for t in MODELS:
        E, P = Es[t], Ps[t]
        r = dict(model=MODELS[t], tag=t)
        for b in BINS:
            for lab, Ns in (("8", (8,)), ("48", (4, 6, 8))):
                y = E[E.yes & (E.bin == b) & E.N.isin(Ns)].m.to_numpy()
                n = E[~E.yes & E.N.isin(Ns)].m.to_numpy()
                r[f"e{lab}_{b}"] = auc(y, n)
                r[f"em{lab}_{b}"] = y.mean()
            r[f"f8_{b}"] = auc(P[P.N == 8].m_yes.to_numpy(), P[(P.N == 8) & (P.bin == b)].m_no.to_numpy())
        r["e8_spread"] = max(r[f"e8_{b}"] for b in BINS) - min(r[f"e8_{b}"] for b in BINS)
        r["e48_spread"] = max(r[f"e48_{b}"] for b in BINS) - min(r[f"e48_{b}"] for b in BINS)
        r["f8_spread"] = max(r[f"f8_{b}"] for b in BINS) - min(r[f"f8_{b}"] for b in BINS)
        a = {n: auc(P[P.N == n].m_yes.to_numpy(), P[P.N == n].m_no.to_numpy()) for n in NS}
        r["f_drop"] = a[2] - a[8]
        drow.append(r)
        say(f"  {MODELS[t]:15s} ∃ N=8 " + " ".join(f"{b} {r[f'e8_{b}']:.3f}" for b in BINS) + f" (폭 {r['e8_spread']:.3f}; N4–8 폭 {r['e48_spread']:.3f})"
            f" | ∃ 평균 m N=8 " + " ".join(f"{b} {r[f'em8_{b}']:.2f}" for b in BINS) +
            " | ∀ N=8 " + " ".join(f"{b} {r[f'f8_{b}']:.3f}" for b in BINS) + f" (폭 {r['f8_spread']:.3f}) | ∀ 하락 {r['f_drop']:.3f}")
    Dt = pd.DataFrame(drow)
    Dt.to_csv(f"{out}/D_exists_vs_forall.csv", index=False)
    # E
    say("\n######## E. 학생 b (M2-Min) 의 자리별 교정: N=8 구간별 이득 = Δ(b) − Δ(바닐라) [CI], 이득의 몫 / 쌍의 몫, b 의 구간별 γ")
    erow = []
    for t in STUDENTS:
        Pb, _ = load(t, "both")
        Pv = Ps[t]
        j = Pv.merge(Pb[["seed", "pair", "delta"]], on=["seed", "pair"], suffixes=("", "_b"))
        j["gain"] = j.delta_b - j.delta
        j8 = j[j.N == 8]
        tot_gain = j8.gain.sum()
        parts = []
        for b in BINS:
            x = j8[j8.bin == b].gain.to_numpy()
            mu, lo, hi = mean_ci(x, rng)
            gb, glo, ghi = gamma_ci(Pb[Pb.bin == b], BIN_NS[b], rng)
            gv = B[(B.tag == t) & (B.bin == b)].iloc[0].g
            erow.append(dict(model=MODELS[t], tag=t, bin=b, gain=mu, lo=lo, hi=hi, share_gain=x.sum() / tot_gain,
                             share_pairs=len(x) / len(j8), g_b=gb, g_b_lo=glo, g_b_hi=ghi, g_v=gv))
            parts.append(f"{b} {mu:+.2f} [{lo:+.2f}, {hi:+.2f}] 몫 {x.sum() / tot_gain:.2f}/{len(x) / len(j8):.2f} γ b {gb:.2f} (바닐라 {gv:.2f})")
        say(f"  {MODELS[t]:15s} " + " | ".join(parts))
    Et = pd.DataFrame(erow)
    Et.to_csv(f"{out}/E_student_bins.csv", index=False)
    # F
    say("\n######## F. questions_bigN (N=12/16) 을 쓴 파일과 test_extN 대체 가능성")
    Ft = bign_scan()
    Ft.to_csv(f"{out}/F_bigN_audit.csv", index=False)
    for _, r in Ft.iterrows():
        say(f"  {r.file} ({r.kind}{', N ' + '/'.join(map(str, r.Ns)) if r.Ns else ''}): {r['대체']}")
    judge(elig, A, B, Ct, lo, Dt, Et, say)
    figure(Ps, elig, out)
    open(f"{out}/report.txt", "w").write("\n".join(L) + "\n")


def judge(elig, A, B, Ct, lo_eff, Dt, Et, say):
    ok = lambda b: "맞음" if b else "틀림"  # noqa: E731
    say(f"\n######## 사전 예측 판정 (P143–P149). 적격 모델 {len(elig)}개: " + ", ".join(MODELS[t] for t in elig))
    Be = B[B.tag.isin(elig)]
    pt = all(((g.g >= 0.5) & (g.lo > 0)).all() for _, g in Be.groupby("tag"))
    strict = sum((g.lo > 0.5).all() for _, g in Be.groupby("tag"))
    say(f"P143 세 구간 γ ≥ 0.5 이고 CI 하한 > 0 (적격 모두): {pt} | 엄격 (세 구간 CI 하한 > 0.5): {strict}/{len(elig)} (기준 절반 이상) "
        f"-> {ok(pt and strict >= len(elig) / 2)}")
    Ae = A[A.tag.isin(elig) & A.bin.isin(["앞", "뒤"])]
    c = int((Ae.ratio < 0.5).sum())
    say(f"P144 앞·뒤 Δ(8)/Δ(2) < 0.5: {c}/{len(Ae)} (기준 모두) -> {ok(c == len(Ae))}")
    pm = Ct[Ct.tag.isin(elig)]
    c = int((pm["diff"] > 0).sum())
    say(f"P145 합친 회귀 (N 효과 − 자리 효과) CI 하한 {lo_eff:+.2f} > 0, 모델별 양수 {c}/{len(elig)} (기준 3/4 이상) -> "
        f"{ok(lo_eff > 0 and c >= 0.75 * len(elig))}")
    c = int((A[A.bin == "뒤"].set_index("tag").d8 > A[A.bin == "앞"].set_index("tag").d8).sum())
    say(f"P146 N=8 Δ(뒤) > Δ(앞): {c}/7 (기준 5) -> {ok(c >= 5)}")
    De = Dt[Dt.tag.isin(elig)]
    c = int((De.f_drop > De.f8_spread).sum())
    say(f"P147 ∀ AUC 하락 > N=8 반례 구간 AUC 폭: {c}/{len(De)} (기준 모두) -> {ok(c == len(De))}")
    c = int((Dt.e8_spread >= 0.02).sum())
    say(f"P148 (확신 낮음) ∃ N=8 구간 AUC 폭 ≥ .02: {c}/7 (기준 4) -> {ok(c >= 4)}")
    c = sum((g.lo > 0).all() for _, g in Et.groupby("tag"))
    say(f"P149 b 의 N=8 이득이 세 구간 모두 CI 하한 > 0: {c}/3 (기준 3) -> {ok(c == 3)}")
    say("\n######## 판정 (5절 표)")
    p143 = pt and strict >= len(elig) / 2
    p145 = lo_eff > 0 and int((pm["diff"] > 0).sum()) >= 0.75 * len(elig)
    bad = Be[Be.hi < 0.5]
    if len(bad):
        v = "주장 수정 (희석이 없는 구간: " + ", ".join(f"{r.model} {r.bin}" for r in bad.itertuples()) + ")"
    elif p143:
        v = "위치 편향만으로 설명되지 않음" if p145 else "희석은 모든 자리에서, 자리 효과도 큼"
    else:
        v = "모델마다 갈림"
    say(f"전체: {v}")


def figure(Ps, elig, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), sharex=True)
    col = {"앞": "#264653", "가운데": "#e9c46a", "뒤": "#e76f51"}
    lab = {"앞": "first", "가운데": "middle", "뒤": "last"}
    for ax, t in zip(axes.ravel(), MODELS):
        P = Ps[t]
        for b in BINS:
            Ns = BIN_NS[b]
            mu = [P[(P.bin == b) & (P.N == n)].delta.mean() for n in Ns]
            ax.plot(Ns, mu, marker="o", color=col[b], label=lab[b])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(NS)
        ax.set_xticklabels(NS)
        ax.set_title(MODELS[t] + ("" if t in elig else " (not eligible)"), fontsize=9)
        ax.grid(alpha=.3, which="both")
    axes.ravel()[-1].axis("off")
    axes[0, 0].legend(title="counterexample position", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("mean Δ (log)")
    for ax in axes[1]:
        ax.set_xlabel("N (log)")
    fig.suptitle("∀ minimal-pair Δ vs N by counterexample position (COCO test, seeds 1–3)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/bin_delta_vs_N.png", dpi=150)


if __name__ == "__main__":
    cmd, out = sys.argv[1], sys.argv[2]
    if cmd == "run":
        if os.environ.get("POSITION_COMMITTED") != "1":
            raise SystemExit("예측을 커밋한 뒤에만 돌린다. 확인했으면 POSITION_COMMITTED=1")
        run(out)
