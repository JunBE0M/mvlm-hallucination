#!/usr/bin/env bash
# 외부 벤치마크 문항이 쓰는 COCO 2017 사진만 받는다 (docs/external_benchmarks.md).
#   bash logs/fetch_coco_images.sh vhs     # src.bench_vhs images 의 목록 (train2017/... val2017/...)
#   bash logs/fetch_coco_images.sh live    # src.bench_live images
#   PAR=32 bash logs/fetch_coco_images.sh vhs   # 동시 다운로드 수 (기본 64). 이미 있는 파일은 건너뜀
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${1:?vhs 또는 live}
LIST=$(mktemp)
python -m src.bench_$NAME images > "$LIST"
echo "필요한 사진: $(wc -l < "$LIST" | tr -d ' ')장"
mkdir -p train2017 val2017
missing() { while read -r p; do [ -s "$p" ] || echo "$p"; done < "$LIST"; }
missing | xargs -P "${PAR:-64}" -I{} sh -c \
  'wget -q -T 30 -t 3 -O "{}.part" "http://images.cocodataset.org/{}" && mv "{}.part" "{}" || rm -f "{}.part"'
N=$(missing | wc -l | tr -d ' ')
echo "없는 파일: ${N}장"
[ "$N" -gt 0 ] && missing | head -5
rm -f "$LIST"
[ "$N" -eq 0 ]
