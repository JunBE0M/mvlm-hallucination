#!/usr/bin/env bash
# MIHBench Existence (adversarial/popular/random, N=3, 2400문항): base / M2 / DAB / M1, Qwen2.5-VL 3B·7B
# GPU 4장: 0=7B base→DAB, 1=7B M2→M1, 2=3B base→DAB, 3=3B M2→M1
set -u
cd "$(dirname "$0")/.."
source /venv/main/bin/activate
export HF_HOME=/workspace/hf_cache
Q=data/mihbench/all.jsonl
R=results/mihbench/raw
mkdir -p $R logs/run
run () { local gpu=$1 tag=$2 model=$3 kind=$4
  case $kind in
    base) CUDA_VISIBLE_DEVICES=$gpu python -m src.run_eval --model $model --questions $Q --out $R/base_$tag.csv ;;
    dab)  CUDA_VISIBLE_DEVICES=$gpu python -m src.dab --model $model --questions $Q --alpha 0.5 --base_ratio 0.2 --out $R/dab_a0.5_$tag.csv ;;
    m2)   CUDA_VISIBLE_DEVICES=$gpu python -m src.isolated --model $model --questions $Q --mode post --out $R/m2_$tag.csv ;;
    m1)   CUDA_VISIBLE_DEVICES=$gpu python -m src.per_image --model $model --questions $Q --out $R/m1_single_$tag.csv &&
          python -m src.per_image --aggregate --questions $Q --single $R/m1_single_$tag.csv --out $R/m1_agg_$tag.csv ;;
  esac > logs/run/mih_${kind}_$tag.log 2>&1
  echo "done $kind $tag exit=$?"
}
( run 0 qwen7b qwen2.5-vl-7b base; run 0 qwen7b qwen2.5-vl-7b dab ) &
( run 1 qwen7b qwen2.5-vl-7b m2;   run 1 qwen7b qwen2.5-vl-7b m1 ) &
( run 2 qwen3b qwen2.5-vl-3b base; run 2 qwen3b qwen2.5-vl-3b dab ) &
( run 3 qwen3b qwen2.5-vl-3b m2;   run 3 qwen3b qwen2.5-vl-3b m1 ) &
wait
echo ALL_DONE
