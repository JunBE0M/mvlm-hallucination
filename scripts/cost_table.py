"""방법 간 비용 표 (사후 정리, 새 측정 없음). 레포 루트에서:
    python scripts/cost_table.py      # -> results/coco2017_custom/analysis/cost_table.md (+ cost_runs.csv)

출처: results/*/compute/*.csv (src.track 기록: 시작·끝·벽시계 초·VRAM), results/cot/raw/*.csv 의 문항별 sec·생성 토큰.
문항당 시간 = 벽시계 초 ÷ 출력 행 수 (모델 적재 시간 포함, batch 1: 코드가 문항을 하나씩 처리한다).
N=8 값: 같은 날·같은 방법·같은 모델에서 평균 N 이 다른 실행(test N 2–8 평균 5, test_extN N 10–14 평균 12)이 둘 이상이면
문항당 시간 = a + b·(평균 N) 직선으로 N=8 을 읽는다. 하나뿐이면 평균 N 의 값을 그대로 쓰고 표에 평균 N 을 적는다.
날(서버 세션)이 다르면 같은 RTX 4090 48GB 라도 따로 표시한다.
"""
import glob
import os

import numpy as np
import pandas as pd

OUT = "results/coco2017_custom/analysis"
MODEL = "qwen2.5-vl-7b"


def load_runs():
    D = pd.concat([pd.read_csv(f).assign(log=f) for f in glob.glob("results/*/compute/*.csv")], ignore_index=True)
    D = D.drop_duplicates(["start", "cmd"])
    D = D[(D.model == MODEL) & (D.exit_code == 0)].copy()
    D["day"] = D.start.str[:10]
    D["adapter"] = D.cmd.str.contains("--adapter")
    D["kind"] = np.select(
        [D.module.eq("src.run_eval") & ~D.adapter, D.module.eq("src.run_eval") & D.adapter, D.module.eq("src.per_image") & ~D.adapter
         & ~D.cmd.str.contains("--config"), D.module.eq("src.isolated"), D.module.eq("src.dab") & ~D.cmd.str.contains("image_labels"),
         D.module.eq("src.distill")],
        ["바닐라", "학생 (LoRA)", "M1 (사진 한 장씩)", "M2 (격리, post)", "DAB", "학생 학습"], default="")
    D = D[D.kind != ""]
    rows, Nbar = [], []
    for r in D.itertuples():
        n, nb = np.nan, np.nan
        out = r.out if isinstance(r.out, str) else ""
        if out and not os.path.exists(out):     # 나중에 raw/vanilla, raw/b, raw/m1 등으로 옮긴 파일은 이름으로 찾는다
            hit = glob.glob(f"results/**/{os.path.basename(out)}", recursive=True)
            out = hit[0] if len(hit) == 1 else ""
        if r.kind != "학생 학습" and out:
            o = pd.read_csv(out, usecols=lambda c: c in ("qid", "N", "key"))
            n = len(o)
            nb = o.N.mean() if "N" in o else 1.0
        rows.append(n)
        Nbar.append(nb)
    D["n_rows"], D["N_mean"] = rows, Nbar
    D["sec_per_row"] = D.elapsed_s / D.n_rows
    return D


def at_N8(g):
    """같은 날 같은 방법의 실행들로 문항당 시간을 N=8 에서 읽는다"""
    g = g.dropna(subset=["sec_per_row"])
    g = g[g.n_rows >= 100]
    if g.N_mean.nunique() >= 2:
        b, a = np.polyfit(g.N_mean, g.sec_per_row, 1)
        return a + 8 * b, "직선 (평균 N " + "/".join(f"{x:.0f}" for x in sorted(g.N_mean.unique())) + ")"
    if len(g):
        return g.sec_per_row.median(), f"평균 N {g.N_mean.iloc[0]:.1f} 의 값"
    return np.nan, "기록 없음"


def cot_costs():
    out = []
    for c in ("R", "S", "SR", "SL", "Z", "O"):
        p = f"results/cot/raw/cot_s1_test_{c}_qwen7b.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        d8 = d[d.N == 8]
        out.append(dict(cond=c, sec8=d8.sec.mean(), tok8=d8.n_gen_tokens.mean(), sec_all=d.sec.mean(), tok_all=d.n_gen_tokens.mean(), n=len(d)))
    return pd.DataFrame(out)


def main():
    D = load_runs()
    D.to_csv(f"{OUT}/cost_runs.csv", index=False)
    L = ["# 비용 표 (사후 정리, 새 측정 없음)", "",
         "- 생성: `python scripts/cost_table.py`. 출처는 `results/*/compute/*.csv` (실행마다 벽시계 초와 VRAM)와 `results/cot/raw/` (문항별 초, 생성 토큰). 실행 목록은 `cost_runs.csv`.",
         "- 모델: Qwen2.5-VL-7B. GPU: 모든 기록이 NVIDIA GeForce RTX 4090 48GB, 한 장. batch 1 (코드가 문항을 하나씩 처리한다).",
         "- 문항당 시간은 벽시계 ÷ 출력 행 수라 모델 적재 시간(약 1분)이 들어 있다. 실행이 길수록 그 몫은 작다.",
         "- N=8 값: 같은 날 평균 N이 다른 실행이 둘 이상이면 (문항당 초 = a + b·평균 N) 직선에서 읽는다. 아니면 평균 N의 값을 그대로 적는다.",
         "- **같은 날(같은 서버 세션)에 잰 값끼리만 바로 비교한다.** 날이 다르면 같은 종류의 GPU라도 서버가 다르다 (12-01, 12-03 등).", "",
         "## 1. 추론 비용 (문항당)", "",
         "| 방법 | forward 수 (N장 묶음 하나) | 생성 토큰 | 날 (서버 세션) | 실행 수 | 문항당 초 (N=8) | 읽은 방법 | VRAM 최대 (GB) |", "|---|---|---|---|---|---|---|---|"]
    forms = {"바닐라": "1", "학생 (LoRA)": "1 (LoRA 가중치 추가)", "M1 (사진 한 장씩)": "N (사진마다 1, 집계는 CPU)",
             "M2 (격리, post)": "N + 1 (사진마다 격리 판독 N회 + 묶음 1회)", "DAB": "1 (+ attention 개입, batch 1 전용)"}
    vals = {}
    for kind in forms:
        g = D[D.kind == kind]
        for day, gd in g.groupby("day"):
            if kind.startswith("M1"):
                s1 = gd[gd.n_rows >= 100].sec_per_row.median()
                v, how = 8 * s1, f"사진 한 장 {s1:.3f}초 × 8"
            else:
                v, how = at_N8(gd)
            if kind.startswith("M2") and "평균 N" in how:     # 한 실행뿐이면 forward 한 번의 시간으로 N=8 을 어림한다
                nb = gd.N_mean.dropna().iloc[0]
                v, how = v / (nb + 1) * 9, f"평균 N {nb:.1f} 실행의 forward 1회 시간 × 9 (어림)"
            vals[(kind, day)] = v
            L.append(f"| {kind} | {forms[kind]} | 0 | {day} | {len(gd)} | {v:.3f} | {how} | {gd.vram_peak_gb.max():.1f} |")
    C = cot_costs()
    for _, r in C.iterrows():
        L.append(f"| CoT {r.cond} (`cot_prompt_control.md`) | 1 + 생성 | {r.tok8:.0f} (N=8 평균; 전체 {r.tok_all:.0f}) | 2026-12-03 | 1 | {r.sec8:.2f} | 문항별 기록의 N=8 평균 | — |")
    L += ["| FOCUS | N + 1 | 0 | — | 0 | — | 이 시기(seed 1–3)의 실행 기록 없음. 옛 seed-0 시기 결과(`results/agg`)만 있어 시간은 적지 않는다 | — |",
          "| 그룹 테스팅 | 묶음을 나눠 여러 번 (적응형, 최악 O(log N)–N) | 0 | — | 0 | — | 이 시기의 실행 기록 없음 (`results/novelty/D_group.csv`는 옛 seed-0 시기) | — |", ""]
    T = D[D.kind == "학생 학습"]
    L += ["## 2. 학습 비용 (학생만)", "",
          "| 날 | 학생 (LoRA r16) | step 수 | 벽시계 (분) | VRAM 최대 (GB) |", "|---|---|---|---|---|"]
    for _, r in T.sort_values("start").iterrows():
        name = r.cmd.split("--out_dir ")[-1].split("/")[-1] if "--out_dir" in r.cmd else "?"
        steps = "400 (1 epoch, train 3,200문항 / 묶음 8)" if "_both" in name else "1 epoch (step 수는 학습 로그에만 있음)"
        L.append(f"| {r.day} | {name} | {steps} | {r.elapsed_s / 60:.1f} | {r.vram_peak_gb:.1f} |")
    L += ["", "- teacher 점수(M2 또는 M1)를 train에서 만드는 비용은 따로다. M2-Min teacher는 train 문항마다 N + 1 forward이고, M1-Min teacher는 train 사진마다 1 forward다 (`b_controls.md` 9절: 7B train M1 약 0.71 GPU시간).",
          "- 학습은 한 번 하고 나면 추론 비용이 바닐라와 같다 (forward 1회). M1·M2는 문항마다 N배 또는 N + 1배가 든다.", ""]
    L += ["## 3. 같은 세션 비교 (요약)", ""]
    for day, gd in D[D.kind.isin(list(forms))].groupby("day"):
        ks = gd.kind.unique()
        if len(ks) >= 2:
            parts = [f"{k} {vals[(k, day)]:.2f}초" for k in forms if k in ks]
            L.append(f"- {day}: " + ", ".join(parts))
    b1 = vals.get(("바닐라", "2026-12-01"))
    r1 = {k: vals.get((k, "2026-12-01")) / b1 for k in forms if (k, "2026-12-01") in vals}
    cot = C.set_index("cond").sec8
    b3 = vals.get(("바닐라", "2026-12-03"))
    L += ["", "- 읽는 법: 다섯 방법이 모두 있는 세션은 2026-12-01 하나다. 그 세션에서 바닐라 대비 N=8 문항당 시간은 " +
          ", ".join(f"{k} {v:.1f}배" for k, v in r1.items() if k != "바닐라") + "다 (M2는 한 실행으로 어림).",
          f"- CoT (2026-12-03): 같은 날 바닐라 {b3:.2f}초 대비 S {cot['S'] / b3:.1f}배, SR {cot['SR'] / b3:.1f}배, Z {cot['Z'] / b3:.1f}배 (생성 토큰 때문).",
          "- 한계: 문항당 시간에 모델 적재가 들어 있고, 실행마다 문항 수가 달라 그 몫이 다르다. 사진 한 장 판독(M1)은 사진 크기가 작아 묶음 forward 1회보다 빠르다. "
          "FOCUS와 그룹 테스팅은 이 시기에 실행하지 않아 식만 적었다.", ""]
    open(f"{OUT}/cost_table.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
