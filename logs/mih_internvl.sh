#!/usr/bin/env bash
# MIHBench: InternVL3-8B 의 base / DAB / M2(∀ readout) / M1 (logs/ours_exq.sh test 가 끝난 뒤 실행)
set -u
cd "$(dirname "$0")/.."
until grep -q ALL_DONE logs/ours_exq_test.log; do sleep 30; done
source /venv/main/bin/activate >/dev/null; export HF_HOME=/workspace/hf_cache
Q=data/mihbench/all.jsonl; R=results/mihbench/raw; M=internvl3-8b; T=internvl8b
(CUDA_VISIBLE_DEVICES=0 python -m src.run_eval --model $M --questions $Q --out $R/base_$T.csv > logs/run/mih_base_$T.log 2>&1; echo "done base $?") &
(CUDA_VISIBLE_DEVICES=1 python -m src.dab --model $M --questions $Q --alpha 0.5 --base_ratio 0.2 --out $R/dab_a0.5_$T.csv > logs/run/mih_dab_$T.log 2>&1; echo "done dab $?") &
(CUDA_VISIBLE_DEVICES=2 python -m src.isolated --model $M --questions $Q --mode post --out $R/m2_$T.csv > logs/run/mih_m2_$T.log 2>&1; echo "done m2 $?") &
(CUDA_VISIBLE_DEVICES=3 python -m src.per_image --model $M --questions $Q --out $R/m1_single_$T.csv > logs/run/mih_m1_$T.log 2>&1 &&
 python -m src.per_image --aggregate --questions $Q --single $R/m1_single_$T.csv --out $R/m1_agg_$T.csv >> logs/run/mih_m1_$T.log 2>&1; echo "done m1 $?") &
wait; echo ALL_DONE
