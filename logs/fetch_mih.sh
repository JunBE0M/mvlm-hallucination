#!/usr/bin/env bash
# MIHBench Existence 사진 (docs/mihbench_students.md): data/mih/existence.jsonl 이 쓰는 COCO 2017 사진 500장만 받는다.
#   우리 분할에서 뺀 사진이라 train2017/ 쪽(427장)은 fetch_train2017.sh 로 받아지지 않는다. val2017/ 쪽(73장)은 setup.sh 가 받는다.
#   bash logs/fetch_mih.sh          # 파이썬 환경을 켠 상태로 실행. 레포 루트의 train2017/·val2017/ 에 저장, 이미 있는 파일은 건너뜀
#   PAR=16 bash logs/fetch_mih.sh   # 동시 다운로드 수 조정 (기본 32)
set -euo pipefail
cd "$(dirname "$0")/.."
LIST=$(mktemp)
python -m src.bench_mih images > "$LIST"
echo "필요한 사진: $(wc -l < "$LIST" | tr -d ' ')장"
mkdir -p train2017 val2017
missing() { while read -r p; do [ -s "$p" ] || echo "$p"; done < "$LIST"; }
missing | xargs -P "${PAR:-32}" -I{} sh -c \
  'wget -q -T 30 -t 3 -O "{}.part" "http://images.cocodataset.org/{}" && mv "{}.part" "{}" || rm -f "{}.part"'
N=$(missing | wc -l | tr -d ' ')
echo "없는 파일: ${N}장"
[ "$N" -gt 0 ] && missing | head -5
rm -f "$LIST"
[ "$N" -eq 0 ]
