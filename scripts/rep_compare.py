"""서버 재현 확인: /tmp/rep_{T}.csv (seed 1 test 앞 24문항) 와 기존 결과 비교. 레포 루트에서: python <이 파일> <rep 폴더>"""
import sys

import pandas as pd

D = sys.argv[1]
R = "results/coco2017_custom/raw/vanilla/coco2017_s1_e1_test_{T}.csv"
for T in ("qwen7b", "qwen3b", "internvl8b", "llavaov7b", "qwen3vl8b"):
    try:
        a = pd.read_csv(f"{D}/rep_{T}.csv").set_index("qid")
    except FileNotFoundError:
        print(f"{T}: 재현 파일 없음")
        continue
    b = pd.read_csv(R.format(T=T)).drop_duplicates("qid").set_index("qid").reindex(a.index)
    d = (a.m - b.m).abs()
    agree = ((a.m > 0) == (b.m > 0)).mean()
    print(f"{T}: {len(a)}문항, 판정 일치 {agree * 100:.0f}%, 점수 차이 평균 {d.mean():.4f} 최대 {d.max():.4f}")
