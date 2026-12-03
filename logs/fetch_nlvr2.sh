#!/usr/bin/env bash
# NLVR2 순수 ∀ / ∃ 문항 준비 (docs/nlvr2_check.md). 파이썬 환경을 켠 상태로 레포 루트에서:  bash logs/fetch_nlvr2.sh
#   1) 문장 json(dev, test1, test2)과 원저자 해시(dev, test1)를 bench/nlvr2/ 에 받는다 (github.com/lil-lab/nlvr, 문장·정답 CC-BY-4.0)
#   2) 고른 문항의 사진만 URL 에서 받는다 (bench/nlvr2/images/, 재배포 금지. 이미 받은 사진은 건너뜀)
#   3) python -m src.bench_nlvr2 convert -> data/nlvr2/quant.jsonl, manifest.json
#   서버에서는 사진을 다시 받지 않고 로컬의 bench/nlvr2/images/ 를 rsync 로 올려도 된다 (그때는 SKIP_DOWNLOAD=1).
set -euo pipefail
cd "$(dirname "$0")/.."
U=https://raw.githubusercontent.com/lil-lab/nlvr/master/nlvr2
mkdir -p bench/nlvr2/data bench/nlvr2/hashes bench/nlvr2/images
for s in dev test1 test2; do
  [ -s bench/nlvr2/data/$s.json ] || curl -sfL -o bench/nlvr2/data/$s.json "$U/data/$s.json"
done
for s in dev test1; do
  [ -s bench/nlvr2/hashes/${s}_hashes.json ] || curl -sfL -o bench/nlvr2/hashes/${s}_hashes.json "$U/util/hashes/${s}_hashes.json"
done
wc -l bench/nlvr2/data/*.json
[ "${SKIP_DOWNLOAD:-0}" = 1 ] || python -m src.bench_nlvr2 download --workers "${PAR:-32}"
python -m src.bench_nlvr2 convert
