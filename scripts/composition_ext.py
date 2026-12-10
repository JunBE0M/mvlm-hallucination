"""실험 D 확장 분석: 7개 모델 × 분할 1·2·3 (docs/composition_ext.md). 레포 루트에서:
  python scripts/composition_ext.py mock <out_dir>                               # 가짜 점수로 판정 로직만 확인
  COMPOSITION_EXT_COMMITTED=1 python scripts/composition_ext.py run <out_dir>    # 사전 예측을 커밋·push 한 뒤에만
지표, 교차검증 겹, 재추출은 scripts/composition_analysis.py 의 analyze 를 그대로 부른다 (그 파일은 바꾸지 않는다).
다른 점은 세 가지뿐이다: 모델 7개, 분할 3개를 합친 300개 시퀀스가 주 분석이고 분할별이 보조, 그림용 곡선(curve.csv)을 함께 낸다.
입력: data/composition/composition_s{S}.jsonl, results/evidence_cd/d_raw/comp_s{S}_e1_{tag}.csv,
      results/coco2017_custom/raw/m1/coco2017_s{S}_m1_single_test_{tag}.csv, results/coco2017_custom/raw/vanilla/coco2017_s{S}_e1_test_{tag}.csv
"""
import os
import subprocess as sp
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import composition_analysis as ca  # noqa: E402

DOC = "docs/composition_ext.md"
FROZEN = ("## 3. ", "## 8. ")          # 이 사이(자료, 분석, 판정 기준, 예측, 결과 사용 규칙)는 예측 커밋 뒤 바꾸지 않는다
MODELS = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B", "internvl8b": "InternVL3-8B",
          "llavaov7b": "LLaVA-OV-7B", "idefics3": "Idefics3-8B", "gemma4": "Gemma 4 12B"}
SEEDS = (1, 2, 3)
_load = ca.load
ca.MODELS = MODELS


def loader(seeds):
    """분할 여러 개를 이어 붙인 load. 재현 차이는 분할별 값의 평균 (문항 수가 같으므로 전체 평균 절댓값 차이와 같다)"""
    def f(tag, mock):
        parts = []
        for s in seeds:
            ca.S = s
            parts.append(_load(tag, mock))
        E, P = (np.concatenate([p[i] for p in parts]) for i in (0, 1))
        M = {q: np.concatenate([p[2][q] for p in parts]) for q in parts[0][2]}
        rep = None if parts[0][3] is None else float(np.mean([p[3] for p in parts]))
        return E, P, M, rep, [x for p in parts for x in p[4]]
    return f


def unit(seeds, mock, say):
    ca.load = loader(seeds)
    rows = []
    for t in MODELS:
        o = ca.analyze(t, mock, say)
        rows.append(dict(tag=t, seeds="".join(map(str, seeds)), **o))
    D = pd.DataFrame(rows)
    D["c127"], D["c128"] = D.phi <= 0.35, D.rho >= 0.5
    D["c129"] = (D.all_dr2 >= 0.10) & (D.all_dr2_lo > 0)
    D["c130"] = (D.psi >= 0.5) & (D.any_dr2 >= 0.10) & (D.any_dr2_lo > 0)
    D["all_verdict"] = np.where(D.all_dr2_lo > 0, "평균형", np.where(D.all_dr2_hi < 0, "min형", "구분되지 않음"))
    D["any_verdict"] = np.where(D.any_dr2_lo > 0, "max형", "구분되지 않음 또는 평균형")
    return D


def curve(mock):
    """그림용: 모델·질문·k 별 공동 판단 점수 평균과 95% CI, 클래스 단위 5겹의 held-out 예측 평균, 단일 사진 점수 요약 (분할 3개 합침)"""
    ca.load = loader(SEEDS)
    rows = []
    for t, name in MODELS.items():
        E, P, M, rep, seq_items = ca.load(t, mock)
        n = len(E)
        fo = ca.folds([c for c, _ in seq_items])["클래스 단위"]
        rng = np.random.default_rng(1)
        BS = [rng.integers(0, n, n) for _ in range(ca.NB)]
        for q, lab in (("all", "All"), ("any", "Any")):
            y = M[q]
            pred, _ = ca.cv_pred(E, y, fo)
            bs = np.array([y[i].mean(0) for i in BS])
            for k in range(ca.K):
                lo, hi = np.percentile(bs[:, k], [2.5, 97.5])
                rows.append(dict(tag=t, model=name, query=lab, k=k, n_seq=n, joint_mean=y[:, k].mean(), ci_lo=lo, ci_hi=hi,
                                 yes_pct=100 * (y[:, k] > 0).mean(), pred_mean=pred["평균"][:, k].mean(), pred_min=pred["min"][:, k].mean(),
                                 pred_max=pred["max"][:, k].mean(), single_mean=E[:, k].mean(), single_min=E[:, k].min(1).mean(),
                                 single_max=E[:, k].max(1).mean()))
    return pd.DataFrame(rows)


def verify():
    """예측 문서가 추적되고 원격에 있으며 고정 구간(3–7절)이 첫 커밋과 같은지, 분석 코드와 문항 파일이 커밋된 그대로인지"""
    def g(*a):
        return sp.run(["git", *a], capture_output=True, text=True)

    track = [DOC, "scripts/composition_ext.py", "scripts/composition_analysis.py"] + [f"data/composition/composition_s{s}.jsonl" for s in SEEDS]
    for f in track:
        if g("ls-files", "--error-unmatch", f).returncode:
            raise SystemExit(f"git 이 추적하지 않음: {f}")
    if g("diff", "--quiet", "HEAD", "--", *track[1:]).returncode:
        raise SystemExit("커밋 뒤에 바뀐 코드·문항 파일이 있음")
    first = g("log", "--diff-filter=A", "--format=%H", "--", DOC).stdout.split()[-1]
    if not g("branch", "-r", "--contains", first).stdout.split():
        raise SystemExit(f"예측 커밋 {first[:7]} 이 원격에 없음 (push 안 됨)")
    part = lambda txt: txt.split(FROZEN[0], 1)[1].split(FROZEN[1], 1)[0]  # noqa: E731
    if part(g("show", f"{first}:{DOC}").stdout) != part(open(DOC).read()):
        raise SystemExit("예측·기준 절(3–7절)이 예측 커밋 뒤에 바뀜")
    return first


def main(out_dir, mock):
    os.makedirs(out_dir, exist_ok=True)
    L = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        L.append(s)

    pd.set_option("display.width", 220)
    say("모의 점수 (판정 로직 확인용)" if mock else "실제 점수")
    say("\n######################## 주 분석: 분할 1·2·3 합침 (모델마다 시퀀스 300개)")
    D = unit(SEEDS, mock, say)
    B = []
    for s in SEEDS:
        say(f"\n######################## 보조: 분할 {s} (모델마다 시퀀스 100개)")
        B.append(unit((s,), mock, say))
    B = pd.concat(B, ignore_index=True)
    D.to_csv(f"{out_dir}/summary_pooled.csv", index=False)
    B.to_csv(f"{out_dir}/summary_by_split.csv", index=False)
    curve(mock).to_csv(f"{out_dir}/curve.csv", index=False)

    say("\n######################## 모델별 판정 (합침. 기준은 docs/evidence_cd.md 7·8절 그대로)")
    cols = ["model", "phi", "rho", "all_dr2", "all_dr2_lo", "all_dr2_hi", "psi", "any_dr2", "any_dr2_lo", "c127", "c128", "c129", "c130",
            "all_verdict", "any_verdict"]
    say(D[cols].round(3).to_string(index=False))
    if not mock:
        say("재현 확인 (분할별, k=0·1 All 200문항과 기존 test 점수의 평균 절댓값 차이, 기준 0.02 이하):")
        say(B.pivot(index="model", columns="seeds", values="repro").round(4).to_string())
    say("\n######################## 사전 예측 판정 (docs/composition_ext.md 6절)")
    j = lambda c: "맞음" if bool(c) else "틀림"  # noqa: E731
    P = D.set_index("tag")
    old, new4 = ["qwen7b", "internvl8b"], ["qwen3b", "llavaov7b", "idefics3", "gemma4"]
    b23 = B[B.tag.isin(old) & B.seeds.isin(["2", "3"])]
    say(f"P192 7B·InternVL3: 합친 자료에서 P127–P130 기준 모두 충족 {P.loc[old, ['c127', 'c128', 'c129', 'c130']].values.tolist()}, "
        f"분할 2·3 각각 All 평균형 {b23.all_verdict.tolist()} -> "
        f"{j(P.loc[old, ['c127', 'c128', 'c129', 'c130']].values.all() and (b23.all_verdict == '평균형').all())}")
    say(f"P193 3B·LLaVA-OV·Idefics3·Gemma 4: 합친 자료에서 P127–P129 기준 모두 충족 {P.loc[new4, ['c127', 'c128', 'c129']].values.tolist()} -> "
        f"{j(P.loc[new4, ['c127', 'c128', 'c129']].values.all())}")
    q = P.loc["qwen3vl8b"]
    say(f"P194 Qwen3-VL: φ > 0.35 이고 7개 모델 중 가장 큼: φ {q.phi:.2f}, 전체 {P.phi.round(2).tolist()} -> {j(q.phi > 0.35 and q.phi == P.phi.max())}")
    say(f"P195 (확신 낮음) Qwen3-VL: All 판정이 평균형이 아님: {q.all_verdict} (차이 {q.all_dr2:+.3f} [{q.all_dr2_lo:+.3f}, {q.all_dr2_hi:+.3f}]) -> "
        f"{j(q.all_verdict != '평균형')}")
    say(f"P196 7개 모델 모두 Any R²(max) − R²(평균) ≥ 0.10, CI 하한 > 0: {P.any_dr2.round(3).tolist()} -> "
        f"{j(((P.any_dr2 >= 0.10) & (P.any_dr2_lo > 0)).all())}")
    open(f"{out_dir}/report.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    cmd, out = sys.argv[1], sys.argv[2]
    if cmd == "run":
        if os.environ.get("COMPOSITION_EXT_COMMITTED") != "1":
            raise SystemExit("본 분석은 사전 예측을 커밋·push 한 뒤에만 돌린다. 확인했으면 COMPOSITION_EXT_COMMITTED=1 을 붙인다")
        print(f"예측 커밋 {verify()} (원격에 있음, 3–7절이 그 커밋과 같음)")
    main(out, mock=(cmd == "mock"))
