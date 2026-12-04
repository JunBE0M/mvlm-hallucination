"""실험 D 분석: 증거 구성비 (docs/evidence_cd.md 6–8절). 레포 루트에서:
  python scripts/composition_analysis.py mock <out_dir>                              # 가짜 점수로 판정 로직만 확인
  EVIDENCE_CD_COMMITTED=1 python scripts/composition_analysis.py run <out_dir>       # 사전 예측을 커밋·push 한 뒤에만
입력: data/composition/composition_s1.jsonl, results/evidence_cd/d_raw/comp_s1_e1_{tag}.csv (src.run_eval 출력),
      results/coco2017_custom/raw/m1/coco2017_s1_m1_single_test_{tag}.csv (단일 사진 점수)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.agg_analysis import softmin  # noqa: E402

MODELS = {"qwen7b": "Qwen2.5-VL-7B", "internvl8b": "InternVL3-8B"}
S, N, K = 1, 8, 9
R = "results/coco2017_custom/raw"
NB = int(os.environ.get("NB", 2000))
_pos = np.logspace(-2, 2, 33)
BETAS = np.concatenate([-_pos[::-1], [0.0], _pos])
AGG = ("평균", "min", "max", "softmin")


def load(tag, mock):
    it = pd.DataFrame([json.loads(l) for l in open(f"data/composition/composition_s{S}.jsonl")])
    s = pd.read_csv(f"{R}/m1/coco2017_s{S}_m1_single_test_{tag}.csv").drop_duplicates(["cls", "image_id"]).set_index(["cls", "image_id"])["m"]
    seqs = sorted(it.seq.unique())
    ix = {q: i for i, q in enumerate(seqs)}
    E = np.zeros((len(seqs), K, N))
    A = it[it.qform == "all"]
    for r in A.itertuples():
        E[ix[r.seq], r.k] = [s[(r.cls, i)] for i in r.image_ids]
    P = np.zeros((len(seqs), K, N), bool)          # 있음 사진 자리
    for r in A.itertuples():
        P[ix[r.seq], r.k, r.present_positions] = True
    M = {}
    if mock:
        rng = np.random.default_rng(0)
        M["all"] = 0.6 * E.mean(2) - 1.0 + rng.normal(0, 1.0, E.shape[:2])
        M["any"] = 0.7 * E.max(2) + rng.normal(0, 1.0, E.shape[:2])
        rep = None
    else:
        m = pd.read_csv(f"results/evidence_cd/d_raw/comp_s{S}_e1_{tag}.csv").drop_duplicates("qid").set_index("qid")["m"].astype(float)
        for q in ("all", "any"):
            M[q] = np.full((len(seqs), K), np.nan)
            for r in it[it.qform == q].itertuples():
                M[q][ix[r.seq], r.k] = m[r.qid]
        assert not np.isnan(M["all"]).any() and not np.isnan(M["any"]).any(), "빠진 문항이 있음"
        old = pd.read_csv(f"{R}/vanilla/coco2017_s{S}_e1_test_{tag}.csv").drop_duplicates("qid").set_index("qid")["m"].astype(float)
        b = A[A.k <= 1]
        rep = float(np.mean([abs(m[r.qid] - old[r.base_qid]) for r in b.itertuples()]))
    seq_items = [(A[A.seq == q].cls.iloc[0], set().union(*A[A.seq == q].image_ids.map(set))) for q in seqs]
    return E, P, M, rep, seq_items


def shares(M):
    a, y = M["all"].mean(0), M["any"].mean(0)
    return dict(phi=(a[0] - a[1]) / (a[0] - a[8]), rho=((a[1] - a[8]) / 7) / (a[0] - a[1]), psi=(y[7] - y[8]) / (y[0] - y[8]))


def feats(E, beta=None):
    F = {"평균": E.mean(2), "min": E.min(2), "max": E.max(2)}
    if beta is not None:
        F["softmin"] = softmin(E.reshape(-1, N), beta).reshape(E.shape[:2])
    return F


def fit(x, y):
    X = np.column_stack([np.ones(x.size), x.ravel()])
    coef, *_ = np.linalg.lstsq(X, y.ravel(), rcond=None)
    return coef


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def folds(seq_cls):
    """주: 클래스 단위 5겹 (겹마다 4개 클래스 = 20개 시퀀스. 같은 (클래스, 사진)이 학습 겹과 평가 겹에 함께 들지 않는다).
    보조: 무작위 시퀀스 5겹. 둘 다 시퀀스를 통째로 한 겹에 둔다"""
    classes = sorted(set(seq_cls))
    cf = {c: k % 5 for k, c in enumerate(np.random.default_rng(0).permutation(classes))}
    return {"클래스 단위": np.array([cf[c] for c in seq_cls]), "무작위 시퀀스": np.random.default_rng(0).permutation(len(seq_cls)) % 5}


def overlap(fold, seq_items):
    """겹마다 평가 겹의 사진 중 학습 겹에도 있는 비율 (사진 번호, (클래스, 사진))"""
    out = {}
    for nm, key in (("사진 번호", lambda c, i: i), ("(클래스, 사진)", lambda c, i: (c, i))):
        v = []
        for f in range(5):
            tr = {key(c, i) for (c, ids), fo in zip(seq_items, fold) if fo != f for i in ids}
            te = {key(c, i) for (c, ids), fo in zip(seq_items, fold) if fo == f for i in ids}
            v.append(len(te & tr) / len(te))
        out[nm] = v
    return out


def cv_pred(E, y, fold):
    """교차검증. 반환: held-out 예측 {집계: [시퀀스, k]}, 겹마다 고른 β"""
    pred, betas = {a: np.zeros_like(y) for a in AGG}, []
    SM = {b: softmin(E.reshape(-1, N), b).reshape(E.shape[:2]) for b in BETAS}
    F = feats(E)
    for f in range(5):
        tr, te = fold != f, fold == f
        for a in ("평균", "min", "max"):
            c = fit(F[a][tr], y[tr])
            pred[a][te] = c[0] + c[1] * F[a][te]
        best = max(BETAS, key=lambda b: r2(y[tr].ravel(), (lambda c: c[0] + c[1] * SM[b][tr].ravel())(fit(SM[b][tr], y[tr]))))
        c = fit(SM[best][tr], y[tr])
        pred["softmin"][te] = c[0] + c[1] * SM[best][te]
        betas.append(best)
    return pred, betas


def analyze(tag, mock, say):
    E, P, M, rep, seq_items = load(tag, mock)
    n = len(E)
    FO = folds([c for c, _ in seq_items])
    rng = np.random.default_rng(1)
    BS = [rng.integers(0, n, n) for _ in range(NB)]
    out = dict(model=MODELS[tag])
    say(f"\n################ {MODELS[tag]} (시퀀스 {n}개)")
    if rep is not None:
        say(f"재현 확인: All 의 k=0·1 200문항과 기존 test 점수의 평균 절댓값 차이 {rep:.4f} (기준 0.02 이하: {'통과' if rep <= 0.02 else '미달'})")
        out["repro"] = rep
    yes = {q: (M[q] > 0).mean(0) for q in M}
    T = pd.DataFrame({"k": range(K), "All 평균 m": M["all"].mean(0), "All Yes %": 100 * yes["all"], "Any 평균 m": M["any"].mean(0),
                      "Any Yes %": 100 * yes["any"], "All 인접 변화": np.r_[np.nan, -np.diff(M["all"].mean(0))],
                      "Any 인접 변화": np.r_[np.nan, -np.diff(M["any"].mean(0))]})
    say(T.round(2).to_string(index=False))
    acc_all = np.r_[yes["all"][0], 1 - yes["all"][1:]].mean()
    acc_any = np.r_[yes["any"][:8], 1 - yes["any"][8]].mean()
    say(f"정확도 (임계값 0, k 9개 평균): All {acc_all:.1%}, Any {acc_any:.1%}")
    sh = shares(M)
    bs = pd.DataFrame([shares({q: M[q][i] for q in M}) for i in BS])
    ref = {a: shares({"all": f, "any": f}) for a, f in feats(E).items()}
    for k_, nm in (("phi", "첫 단계 몫 φ (All)"), ("rho", "뒤 단계 비 ρ (All)"), ("psi", "마지막 단계 몫 ψ (Any)")):
        lo, hi = np.percentile(bs[k_], [2.5, 97.5])
        out[k_], out[k_ + "_lo"], out[k_ + "_hi"] = sh[k_], lo, hi
        say(f"{nm}: {sh[k_]:.2f} [{lo:.2f}, {hi:.2f}] | 참조 평균 {ref['평균'][k_]:.2f}, min {ref['min'][k_]:.2f}, max {ref['max'][k_]:.2f}")
    esd = E.std()
    for fn, fo in FO.items():
        ov = overlap(fo, seq_items)
        say(f"교차검증 {fn} 5겹: 평가 겹 사진 중 학습 겹에도 있는 비율 — 사진 번호 {np.round(ov['사진 번호'], 3).tolist()}, "
            f"(클래스, 사진) {np.round(ov['(클래스, 사진)'], 3).tolist()}")
    for fn, fo in FO.items():
        if fn != "클래스 단위":
            for q, nm in (("all", "All"), ("any", "Any")):
                pred, betas = cv_pred(E, M[q], fo)
                R2 = {a: r2(M[q].ravel(), pred[a].ravel()) for a in AGG}
                say(f"[보조: {fn} 5겹] {nm} held-out R²: " + ", ".join(f"{a} {R2[a]:.3f}" for a in AGG))
    say("[주: 클래스 단위 5겹]")
    for q, nm in (("all", "All"), ("any", "Any")):
        y = M[q]
        pred, betas = cv_pred(E, y, FO["클래스 단위"])
        R2 = {a: r2(y.ravel(), pred[a].ravel()) for a in AGG}
        rmse = {a: float(np.sqrt(((y - pred[a]) ** 2).mean())) for a in AGG}
        bn = float(np.median(betas)) * esd
        say(f"{nm} held-out R² (RMSE): " + ", ".join(f"{a} {R2[a]:.3f} ({rmse[a]:.2f})" for a in AGG)
            + f" | softmin 정규화 β (5겹 중앙값) {bn:+.2f}, 겹별 {[round(float(b * esd), 2) for b in betas]}")
        pairs = (("평균", "min"),) if q == "all" else (("max", "평균"),)
        for a, b in pairs:
            d = [r2(y[i].ravel(), pred[a][i].ravel()) - r2(y[i].ravel(), pred[b][i].ravel()) for i in BS]
            lo, hi = np.percentile(d, [2.5, 97.5])
            out[f"{q}_dr2"], out[f"{q}_dr2_lo"], out[f"{q}_dr2_hi"] = R2[a] - R2[b], lo, hi
            say(f"  R²({a}) − R²({b}) = {R2[a] - R2[b]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        out[f"{q}_beta"] = bn
        best = {}
        for nm2, ks in (("k ≤ 3", [0, 1, 2, 3]), ("k ≥ 5", [5, 6, 7, 8])):
            rr = {a: r2(y[:, ks].ravel(), pred[a][:, ks].ravel()) for a in ("평균", "min", "max")}
            best[nm2] = max(rr, key=rr.get)
            say(f"  {nm2} 구간의 held-out R²: " + ", ".join(f"{a} {v:.3f}" for a, v in rr.items()) + f" -> {best[nm2]}")
        out[f"{q}_best_lo"], out[f"{q}_best_hi"] = best["k ≤ 3"], best["k ≥ 5"]
    fy = yes["all"][1:]                      # All 의 거짓 Yes, k = 1..8
    out["fy_ok"] = bool(all(fy[i] >= fy[i + 1] for i in range(3)) and (fy[3:] <= 0.10).all())
    fn = 1 - yes["any"][:7]                  # Any 의 거짓 No, k = 0..6
    out["fn_ok"] = bool((fn <= 0.05).all())
    say(f"All 거짓 Yes % (k=1..8): {np.round(100 * fy, 1).tolist()} | Any 거짓 No % (k=0..7): {np.round(100 * (1 - yes['any'][:8]), 1).tolist()}")
    ks = [2, 3, 4]                           # P134: k 고정 효과 + 남은 있음 사진의 단일 점수 평균
    pm = np.array([[E[i, k][P[i, k]].mean() for k in ks] for i in range(n)])
    ya = M["all"][:, ks]

    def slope(idx):
        x, y = pm[idx], ya[idx]
        return float(((x - x.mean(0)) * (y - y.mean(0))).sum() / ((x - x.mean(0)) ** 2).sum())

    sl = slope(np.arange(n))
    lo, hi = np.percentile([slope(i) for i in BS], [2.5, 97.5])
    out["comp_slope"], out["comp_lo"] = sl, lo
    say(f"k = 2·3·4 에서 남은 있음 사진의 단일 점수 평균에 대한 m_All 의 기울기: {sl:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    return out


def main(out_dir, mock):
    os.makedirs(out_dir, exist_ok=True)
    L = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        L.append(s)

    pd.set_option("display.width", 220)
    say("모의 점수 (판정 로직 확인용)" if mock else "실제 점수")
    D = pd.DataFrame([analyze(t, mock, say) for t in MODELS])
    D.to_csv(f"{out_dir}/summary.csv", index=False)
    say("\n################ 판정 (7절)")
    for r in D.itertuples():
        va = "평균형" if r.all_dr2_lo > 0 else "min형" if r.all_dr2_hi < 0 else "구분되지 않음"
        vy = "max형 (기존 비대칭과 같음)" if r.any_dr2_lo > 0 else "구분되지 않음 또는 평균형"
        dep = [q for q, lo, hi in (("All", r.all_best_lo, r.all_best_hi), ("Any", r.any_best_lo, r.any_best_hi)) if lo != hi]
        say(f"{r.model}: All {va}, Any {vy}" + (f", 구성비에 따라 달라짐 ({', '.join(dep)})" if dep else ""))
    say("\n################ 사전 예측 판정 (두 모델 모두 충족해야 맞음)")
    j = lambda c: "맞음" if bool(c.all()) else "틀림"  # noqa: E731
    say(f"P127 φ ≤ 0.35: {D.phi.round(2).tolist()} -> {j(D.phi <= 0.35)}")
    say(f"P128 ρ ≥ 0.5: {D.rho.round(2).tolist()} -> {j(D.rho >= 0.5)}")
    say(f"P129 All R²(평균) − R²(min) ≥ 0.10, CI 하한 > 0: {D.all_dr2.round(3).tolist()} -> {j((D.all_dr2 >= 0.10) & (D.all_dr2_lo > 0))}")
    say(f"P130 ψ ≥ 0.50, Any R²(max) − R²(평균) ≥ 0.10, CI 하한 > 0: ψ {D.psi.round(2).tolist()}, 차이 {D.any_dr2.round(3).tolist()} -> "
        f"{j((D.psi >= 0.5) & (D.any_dr2 >= 0.10) & (D.any_dr2_lo > 0))}")
    say(f"P131 정규화 β: All |β| ≤ 1.0, Any ≤ −1.5: All {D.all_beta.round(2).tolist()}, Any {D.any_beta.round(2).tolist()} -> "
        f"{j((D.all_beta.abs() <= 1.0) & (D.any_beta <= -1.5))}")
    say(f"P132 All 거짓 Yes 가 k=1→4 에서 줄고 k ≥ 4 에서 10% 이하: {D.fy_ok.tolist()} -> {j(D.fy_ok)}")
    say(f"P133 (확신 낮음) Any 거짓 No 가 k ≤ 6 에서 5% 이하: {D.fn_ok.tolist()} -> {j(D.fn_ok)}")
    say(f"P134 (확신 낮음) 보상 기울기의 CI 하한 > 0: {D.comp_lo.round(3).tolist()} -> {j(D.comp_lo > 0)}")
    open(f"{out_dir}/report.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    cmd, out = sys.argv[1], sys.argv[2]
    if cmd == "run":
        if os.environ.get("EVIDENCE_CD_COMMITTED") != "1":
            raise SystemExit("본 분석은 사전 예측을 커밋·push 한 뒤에만 돌린다. 확인했으면 EVIDENCE_CD_COMMITTED=1 을 붙인다")
        sys.path.insert(0, "scripts")
        from strength_match import verify_commit
        vc = verify_commit()
        print(f"예측 커밋 {vc['prediction_commit']} (원격: {vc['on_remote']}), 예측·기준 절이 그 커밋과 같음: {vc['frozen_sections_unchanged']}, "
              f"분석 코드 커밋 {vc['code_commit'][:7]} (원격: {vc['code_on_remote']})")
        if not vc["frozen_sections_unchanged"]:
            raise SystemExit("예측·기준 절이 예측 커밋 뒤에 바뀜")
    main(out, mock=(cmd == "mock"))
