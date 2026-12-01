#!/usr/bin/env bash
# Ours 판정 방법 선택(val) -> 동결 후 test/MIHBench 1회. ∃ 문장 격리 판독(--readout_q exists), ∀ 문항만.
#   bash logs/ours_exq.sh val     # 1단계: COCO val (seed 1–3)
#   bash logs/ours_exq.sh test    # 2단계: COCO test (seed 1–3) + MIHBench (선택이 exists 일 때만)
set -u
cd "$(dirname "$0")/.."
SPLIT=$1
mkdir -p results/coco2017_custom/raw/m2_exq logs/run
jobs=()
for tag_model in qwen3b:qwen2.5-vl-3b qwen7b:qwen2.5-vl-7b internvl8b:internvl3-8b; do
  tag=${tag_model%%:*}; model=${tag_model#*:}
  for s in 1 2 3; do
    jobs+=("$model data/splits/coco2017_seed$s/$SPLIT.jsonl results/coco2017_custom/raw/m2_exq/coco2017_s${s}_m2exq_post_${SPLIT}_${tag}.csv")
  done
  if [ "$SPLIT" = test ]; then
    jobs+=("$model data/mihbench/all.jsonl results/mihbench/raw/m2exq_${tag}.csv")
  fi
done
i=0
for j in "${jobs[@]}"; do echo "$i $j"; i=$((i+1)); done | xargs -P 8 -L 1 bash -c '
  source /venv/main/bin/activate >/dev/null; export HF_HOME=/workspace/hf_cache
  gpu=$(( $0 % 4 )); log=logs/run/$(basename $3 .csv).log
  CUDA_VISIBLE_DEVICES=$gpu python -m src.isolated --model $1 --questions $2 --qtypes forall_yes forall_no \
      --mode post --readout_q exists --skip_full --out $3 > $log 2>&1
  echo "done $(basename $3) exit=$?"'
echo ALL_DONE
