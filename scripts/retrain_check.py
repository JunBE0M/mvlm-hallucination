"""재학습 재현 점검 (2026-12-09, 체크포인트 분실 뒤 원래 명령으로 재학습). 레포 루트에서:
    python scripts/retrain_check.py      # -> results/coco2017_custom/analysis/retrain_check.txt

raw/retrain/coco2017_s{S}_B_e1_test_{T}_{V}.csv (재학습 학생) 를 raw/b/ 의 같은 이름 (원래 학생) 과 같은 문항에서 비교한다.
기준 (general_ability.md 2절, 실행 전 기록): ∀ AUC 차이 ≤ .005 이면 재현, 아니면 POPE 등 새 결과에 "재학습한 학생"으로 표시.
LoRA 학습은 GPU 비결정성 때문에 점수가 비트 단위로 같지는 않다. 점수 상관, 판정 일치율도 함께 적는다.
"""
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

R = "results/coco2017_custom/raw"
OUT = "results/coco2017_custom/analysis/retrain_check.txt"


def main():
    L = ["재학습 재현 점검: 재학습 학생 대 원래 학생, 같은 test 문항. 기준 ∀ AUC 차이 ≤ .005 (general_ability.md 2절)", ""]
    rows = []
    for p in sorted(glob.glob(f"{R}/retrain/coco2017_s*_B_e1_test_*.csv")):
        name = os.path.basename(p)
        S = re.search(r"_s(\d)_", name).group(1)
        q = pd.DataFrame([json.loads(l) for l in open(f"data/splits/coco2017_seed{S}/test.jsonl")]).set_index("qid")
        new = pd.read_csv(p).drop_duplicates("qid").set_index("qid")["m"]
        old_p = f"{R}/b/{name}"
        if not os.path.exists(old_p):
            L.append(f"{name}: 원래 결과 없음")
            continue
        old = pd.read_csv(old_p).drop_duplicates("qid").set_index("qid")["m"]
        done = new.index.intersection(q.index)
        if len(done) < len(q):
            L.append(f"{name}: 평가 진행 중 ({len(done)}/{len(q)}) -> 건너뜀")
            continue
        r = dict(file=name)
        for fam in ("forall", "exists"):
            ix = q.index[q.qtype.str.startswith(fam)]
            yes = (q.answer == "Yes").loc[ix]
            r[f"auc_{fam}_old"], r[f"auc_{fam}_new"] = auc(old.loc[ix], yes), auc(new.loc[ix], yes)
        a, b = old.loc[q.index], new.loc[q.index]
        r["corr"] = float(np.corrcoef(a, b)[0, 1])
        r["agree"] = float(((a > 0) == (b > 0)).mean())
        r["mean_abs_dm"] = float((a - b).abs().mean())
        r["d_forall"] = r["auc_forall_new"] - r["auc_forall_old"]
        r["ok"] = abs(r["d_forall"]) <= 0.005
        rows.append(r)
        L.append(f"{name}: ∀ AUC {r['auc_forall_old']:.4f} → {r['auc_forall_new']:.4f} (차이 {r['d_forall']:+.4f}) | "
                 f"∃ AUC {r['auc_exists_old']:.4f} → {r['auc_exists_new']:.4f} | 점수 상관 {r['corr']:.3f}, 판정 일치 {r['agree']:.1%}, "
                 f"평균 |Δm| {r['mean_abs_dm']:.2f} -> {'재현' if r['ok'] else '어긋남 (> .005)'}")
    if rows:
        T = pd.DataFrame(rows)
        T.to_csv(OUT.replace(".txt", ".csv"), index=False)
        L += ["", f"재현 {int(T.ok.sum())}/{len(T)}"]
    open(OUT, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
