#!/usr/bin/env bash
# 일반화 실험 큐 (2026-11-25, 4x RTX 4090 48GB).  bash logs/queue_gen.sh <model> <tag> [steps...]
#   steps: e1 m1 m2 m0 var big m1big e3 lens m2big  (기본: e1 m1 m2 m0 var big m1big e3)
#   COCO 2017 분할 steps: coco_e1 coco_m1 coco_m2 coco_dab coco_dabtune coco_teacher coco_train_<loss> coco_eval_<loss>
#                         coco_ctrl_<rule> coco_single_<kind> coco_m1s_<이름>  (아래 coco 블록)
#   MIHBench Existence steps: mih_e1 mih_m1 mih_m2 mih_dab mih_eval_<체크포인트 이름>  (아래 mih 블록)
#   NLVR2 순수 ∀/∃ steps: nlvr2_e1 nlvr2_m1 nlvr2_dab nlvr2_eval_<체크포인트 이름>  (아래 nlvr2 블록)
#   Visual Haystacks / LIVE steps: {vhs,live}_e1 {vhs,live}_m1 {vhs,live}_dab {vhs,live}_eval_<체크포인트 이름>  (아래 블록)
cd /workspace/mvlm-hallucination
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${OMP_NUM_THREADS:-6}
M=$1; T=$2; shift 2
STEPS=${*:-e1 m1 m2 m0 var big m1big e3}
R=results/raw
run(){ echo "=== $(date +%H:%M) START $*"; "$@" 2>&1 | grep --line-buffered -vE "Loading weights|Warning|warn"; echo "=== $(date +%H:%M) END rc=${PIPESTATUS[0]}"; }
# COCO 2017 분할 결과 폴더 (docs/coco2017_vanilla.md): raw/ = 원자료, compute/runs.csv = 실행마다 걸린 시간·VRAM 최대·평균
CC=results/coco2017_custom; CR=$CC/raw; mkdir -p $CR/{vanilla,dab,m1,m2,teacher,b}   # raw 는 방법별 하위 폴더
export COMPUTE_LOG=$CC/compute/runs.csv
trun(){ run python -m src.track "$@"; }      # src.track 으로 감싸 실행 (기록만 추가, 실행 결과는 run 과 같음)
# MIHBench Existence (docs/mihbench_students.md): 문항 data/mih/existence.jsonl, 결과 results/mihbench/raw, 실행 기록은 따로
MB=results/mihbench; MR=$MB/raw; MQ=data/mih/existence.jsonl; mkdir -p $MR
mrun(){ run env COMPUTE_LOG=$MB/compute/runs.csv python -m src.track "$@"; }
# NLVR2 순수 ∀/∃ (docs/nlvr2_check.md): 문항 data/nlvr2/quant.jsonl, 결과 results/nlvr2/raw, 실행 기록은 따로
NB2=results/nlvr2; NR=$NB2/raw; NQ=data/nlvr2/quant.jsonl; mkdir -p $NR
nrun(){ run env COMPUTE_LOG=$NB2/compute/runs.csv python -m src.track "$@"; }
# Visual Haystacks / LIVE (docs/external_benchmarks.md): 문항 data/{vhs,live}/quant.jsonl, 결과 results/{vhs,live}/raw
mkdir -p results/vhs/raw results/live/raw
xrun(){ local b=$1; shift; run env COMPUTE_LOG=results/$b/compute/runs.csv python -m src.track "$@"; }
for s in $STEPS; do case $s in
  e1)    run python -m src.run_eval --model $M --out $R/e1_$T.csv ;;
  m1agg) run python -m src.per_image --aggregate --single $R/m1_single_$T.csv --out $R/m1_agg_$T.csv ;;
  m1)    run python -m src.per_image --model $M --out $R/m1_single_$T.csv
         run python -m src.per_image --aggregate --single $R/m1_single_$T.csv --out $R/m1_agg_$T.csv ;;
  m2)    run python -m src.isolated --model $M --qtypes forall_yes forall_no --mode post --out $R/m2_post_$T.csv ;;
  m0)    run python -m src.run_eval --model $M --questions data/questions_neg.jsonl --out $R/m0neg_$T.csv ;;
  var)   run python -m src.run_eval --model $M --questions data/questions_var.jsonl --out $R/e1var_$T.csv ;;
  big)   run python -m src.run_eval --model $M --questions data/questions_bigN.jsonl --out $R/e1big_$T.csv ;;
  m1big) run python -m src.per_image --model $M --questions data/questions_bigN.jsonl --out $R/m1_single_big_$T.csv ;;
  e3)    run python -m src.intervene --model $M --qtypes forall_no --conditions none:1 absent:4 absent:0 present:4 --out_dir $R/e3_$T ;;
  lens)  run python -m src.lens --model $M --out $R/lens_$T.csv ;;
  small) run python -m src.run_eval --model $M --questions data/questions_small.jsonl --out $R/e1small_$T.csv ;;
  m1small) run python -m src.per_image --model $M --questions data/questions_small.jsonl --out $R/m1_single_small_$T.csv ;;
  m2big) run python -m src.isolated --model $M --questions data/questions_bigN.jsonl --qtypes forall_yes forall_no --mode post --out $R/m2_post_big_$T.csv ;;
  # ---- COCO 2017 분할 coco2017_seed1·2·3 (docs/split_coco.md, 2026-11-28). 문항 data/splits/coco2017_seed$S/{train,val,test,test_extN}.jsonl
  #   결과 results/coco2017_custom/raw/<방법 폴더>/coco2017_s${S}_<method>_<split>_$T.csv  (폴더: vanilla dab m1 m2 teacher b)
  #   DSEEDS: 데이터 seed (기본 1 2 3). seed 마다 train/val/test 가 따로 있고, B 학습 seed 도 같은 값을 쓴다
  #   SPLITS: 평가할 split. 학습 없는 방법(coco_e1/m1/m2)의 기본값은 val test.
  #           선택이 있는 방법(coco_dab, coco_eval_*)의 기본값은 val 뿐이다. seed 마다 val 로 설정을 동결한 뒤 SPLITS=test 로 1회
  coco_e1)  for S in ${DSEEDS:-1 2 3}; do for sp in ${SPLITS:-val test}; do Q=data/splits/coco2017_seed$S/$sp.jsonl
              trun src.run_eval --model $M --questions $Q --out $CR/vanilla/coco2017_s${S}_e1_${sp}_$T.csv; done; done ;;
  coco_m1)  for S in ${DSEEDS:-1 2 3}; do for sp in ${SPLITS:-val test}; do Q=data/splits/coco2017_seed$S/$sp.jsonl
              trun src.per_image --model $M --questions $Q --out $CR/m1/coco2017_s${S}_m1_single_${sp}_$T.csv
              trun src.per_image --aggregate --questions $Q --single $CR/m1/coco2017_s${S}_m1_single_${sp}_$T.csv --out $CR/m1/coco2017_s${S}_m1_agg_${sp}_$T.csv; done; done ;;
  coco_m2)  for S in ${DSEEDS:-1 2 3}; do for sp in ${SPLITS:-val test}; do Q=data/splits/coco2017_seed$S/$sp.jsonl
              trun src.isolated --model $M --questions $Q --mode post --out $CR/m2/coco2017_s${S}_m2_post_${sp}_$T.csv; done; done ;;
  #   DAB (src/dab.py): ALPHAS 별로 한 파일. 기본은 논문값 α=0.5, base_ratio(BR)=0.2, val 만.
  #   coco_dabtune: seed 마다 val 에서 α 그리드 -> python -m src.dab_eval --splits val 로 seed 별 α 를 고르고 docs/ 에 동결
  #   동결 후 seed 마다: DSEEDS=K SPLITS=test ALPHAS="0.5 <그 seed 에서 고른 값>" bash ... coco_dab
  coco_dab) for S in ${DSEEDS:-1 2 3}; do for a in ${ALPHAS:-0.5}; do for sp in ${SPLITS:-val}; do
              trun src.dab --model $M --questions data/splits/coco2017_seed$S/$sp.jsonl --alpha $a --base_ratio ${BR:-0.2} --out $CR/dab/coco2017_s${S}_dab_a${a}_${sp}_$T.csv; done; done; done ;;
  coco_dabtune) for S in ${DSEEDS:-1 2 3}; do for a in 0.1 0.25 0.5 0.75 1.0; do
              trun src.dab --model $M --questions data/splits/coco2017_seed$S/val.jsonl --alpha $a --base_ratio ${BR:-0.2} --out $CR/dab/coco2017_s${S}_dab_a${a}_val_$T.csv; done; done ;;
  #   B: seed 마다 teacher(M2) -> LoRA 학습 1회(학습 seed = S). GPU 별로 seed 를 나눠 띄우면 기다리는 시간은 1회분
  coco_teacher) for S in ${DSEEDS:-1 2 3}; do
              trun src.isolated --model $M --questions data/splits/coco2017_seed$S/train.jsonl --mode post --out $CR/teacher/coco2017_s${S}_teacher_$T.csv; done ;;
  coco_train_*) L=${s#coco_train_}; for S in ${DSEEDS:-1 2 3}; do C=ckpt/coco2017_s${S}_B_${T}_$L
              trun src.distill train --model $M --teacher $CR/teacher/coco2017_s${S}_teacher_$T.csv --train_q data/splits/coco2017_seed$S/train.jsonl --loss $L --seed $S --out_dir $C
              mkdir -p $CC/train_logs; cp $C/train_log.csv $CC/train_logs/s${S}_${T}_$L.csv; cp $C/train_config.json $CC/train_logs/s${S}_${T}_$L.json; done ;;
  #   대조군 학생 (docs/b_controls.md): teacher 규칙만 바꾸고 나머지는 coco_train_both 와 같다. rule: gt | m2mean | m1min | m1mean
  #   m1min·m1mean 은 먼저 SPLITS=train coco_m1 으로 train M1 을 만든다. 평가는 coco_eval_both_<rule> (체크포인트 이름이 맞음)
  coco_ctrl_*) RU=${s#coco_ctrl_}; for S in ${DSEEDS:-1 2 3}; do C=ckpt/coco2017_s${S}_B_${T}_both_$RU
              X=""; { [ "$RU" = m1min ] || [ "$RU" = m1mean ]; } && X="--teacher_m1 $CR/m1/coco2017_s${S}_m1_agg_train_$T.csv"
              trun src.distill train --model $M --teacher $CR/teacher/coco2017_s${S}_teacher_$T.csv --train_q data/splits/coco2017_seed$S/train.jsonl --loss both --teacher_rule $RU $X --seed $S --out_dir $C
              mkdir -p $CC/train_logs; cp $C/train_log.csv $CC/train_logs/s${S}_${T}_both_$RU.csv; cp $C/train_config.json $CC/train_logs/s${S}_${T}_both_$RU.json; done ;;
  #   단일 사진 학생 (docs/single_image_control.md): 단일 사진 존재 질문만 정답 토큰 CE 로 학습. 학습 루프는 coco_train_ce 와 같다
  #   kind: exp (노출 일치 16,000문항, 묶음 40) | cnt (문항 수 일치 3,200문항, 묶음 8). 둘 다 400 step. 먼저 SPLITS=train coco_m1
  #   평가: coco_eval_single_<kind> (다중 사진), coco_m1s_single_<kind> (학생의 단일 사진 판독 = 조작 확인)
  coco_single_*) K=${s#coco_single_}; G=8; [ "$K" = exp ] && G=40
              for S in ${DSEEDS:-1 2 3}; do C=ckpt/coco2017_s${S}_B_${T}_single_$K
              Q=data/splits/coco2017_seed$S/train_single_$K.jsonl; TC=$CR/teacher/coco2017_s${S}_teacher_single_${K}_$T.csv
              run python -m src.single_train --train_q data/splits/coco2017_seed$S/train.jsonl --single $CR/m1/coco2017_s${S}_m1_single_train_$T.csv --kind $K --seed $S --out_q $Q --out_teacher $TC
              trun src.distill train --model $M --teacher $TC --train_q $Q --loss ce --group $G --seed $S --out_dir $C
              mkdir -p $CC/train_logs; cp $C/train_log.csv $CC/train_logs/s${S}_${T}_single_$K.csv; cp $C/train_config.json $CC/train_logs/s${S}_${T}_single_$K.json; done ;;
  #   학생의 단일 사진 판독 (M1 을 학생 가중치로). 이름은 coco_eval 과 같은 체크포인트 이름 (예: single_exp, both, ce). 기본 split: test
  coco_m1s_*) L=${s#coco_m1s_}; for S in ${DSEEDS:-1 2 3}; do A=ckpt/coco2017_s${S}_B_${T}_$L/${EPOCH:-epoch1}
              for sp in ${SPLITS:-test}; do Q=data/splits/coco2017_seed$S/$sp.jsonl
                trun src.per_image --model $M --adapter $A --questions $Q --out $CR/b/coco2017_s${S}_Bm1_single_${sp}_${T}_$L.csv
                trun src.per_image --aggregate --questions $Q --single $CR/b/coco2017_s${S}_Bm1_single_${sp}_${T}_$L.csv --out $CR/b/coco2017_s${S}_Bm1_agg_${sp}_${T}_$L.csv; done; done ;;
  coco_eval_*) L=${s#coco_eval_}; for S in ${DSEEDS:-1 2 3}; do A=ckpt/coco2017_s${S}_B_${T}_$L/${EPOCH:-epoch1}
              for sp in ${SPLITS:-val}; do
                trun src.run_eval --model $M --adapter $A --questions data/splits/coco2017_seed$S/$sp.jsonl --out $CR/b/coco2017_s${S}_B_e1_${sp}_${T}_$L.csv; done; done ;;
  # ---- MIHBench Existence (docs/mihbench_students.md, 2026-12-01). 사진은 먼저 bash logs/fetch_mih.sh
  #   외부 데이터로 학습하거나 임계값을 고르지 않는다. 결과 파일 이름은 src/bench_mih.py 의 find_methods 와 맞춘다
  #   mih_m1: 사진별 판독 (평균·min 은 집계 파일 하나에). mih_dab: ALPHAS (기본 0.5). mih_eval_<이름>: 학생, DSEEDS 기본 1
  mih_e1)   mrun src.run_eval --model $M --questions $MQ --out $MR/mih_e1_$T.csv ;;
  mih_m1)   mrun src.per_image --model $M --questions $MQ --out $MR/mih_m1_single_$T.csv
            mrun src.per_image --aggregate --questions $MQ --single $MR/mih_m1_single_$T.csv --out $MR/mih_m1_agg_$T.csv ;;
  mih_m2)   mrun src.isolated --model $M --questions $MQ --mode post --out $MR/mih_m2_post_$T.csv ;;
  mih_dab)  for a in ${ALPHAS:-0.5}; do
              mrun src.dab --model $M --questions $MQ --alpha $a --base_ratio ${BR:-0.2} --out $MR/mih_dab_a${a}_$T.csv; done ;;
  mih_eval_*) L=${s#mih_eval_}; for S in ${DSEEDS:-1}; do A=ckpt/coco2017_s${S}_B_${T}_$L/${EPOCH:-epoch1}
              mrun src.run_eval --model $M --adapter $A --questions $MQ --out $MR/mih_s${S}_B_${T}_$L.csv; done ;;
  # ---- NLVR2 순수 ∀/∃ (docs/nlvr2_check.md, 2026-12-01). 사진과 문항은 먼저 bash logs/fetch_nlvr2.sh
  #   nlvr2_m1: 문항의 single_prompt(주어를 "The image" 로 바꾼 문장)로 사진마다 판독, ∀ min / ∃ max. 파일 이름은 src/bench_nlvr2.py 와 맞춘다
  nlvr2_e1)  nrun src.run_eval --model $M --questions $NQ --out $NR/nlvr2_e1_$T.csv ;;
  nlvr2_m1)  nrun src.per_image --model $M --questions $NQ --out $NR/nlvr2_m1_single_$T.csv
             nrun src.per_image --aggregate --questions $NQ --single $NR/nlvr2_m1_single_$T.csv --out $NR/nlvr2_m1_agg_$T.csv ;;
  nlvr2_dab) for a in ${ALPHAS:-0.5}; do
               nrun src.dab --model $M --questions $NQ --alpha $a --base_ratio ${BR:-0.2} --out $NR/nlvr2_dab_a${a}_$T.csv; done ;;
  nlvr2_eval_*) L=${s#nlvr2_eval_}; for S in ${DSEEDS:-1}; do A=ckpt/coco2017_s${S}_B_${T}_$L/${EPOCH:-epoch1}
               nrun src.run_eval --model $M --adapter $A --questions $NQ --out $NR/nlvr2_s${S}_B_${T}_$L.csv; done ;;
  # ---- Visual Haystacks 여러 장 / LIVE 본 실험 (docs/external_benchmarks.md, 2026-12-01). 사진은 bash logs/fetch_coco_images.sh vhs|live
  #   vhs_m1: 기준·대상 물체를 사진마다 단일 질문으로 판독만 한다 (분해 점수는 python -m src.bench_vhs report 가 계산)
  #   live_*: 사진 4장 앞에 "Image k: " 번호 (--image_labels). live_m1: 지정 사진마다 바꾼 질문으로 판독 후 ∀ min / ∃·한 장 max
  vhs_e1)   xrun vhs src.run_eval --model $M --questions data/vhs/quant.jsonl --out results/vhs/raw/vhs_e1_$T.csv ;;
  vhs_m1)   xrun vhs src.per_image --model $M --questions data/vhs/m1_aux.jsonl --out results/vhs/raw/vhs_m1_single_$T.csv ;;
  vhs_dab)  for a in ${ALPHAS:-0.5}; do
              xrun vhs src.dab --model $M --questions data/vhs/quant.jsonl --alpha $a --base_ratio ${BR:-0.2} --out results/vhs/raw/vhs_dab_a${a}_$T.csv; done ;;
  vhs_eval_*) L=${s#vhs_eval_}; for S in ${DSEEDS:-1}; do A=ckpt/coco2017_s${S}_B_${T}_$L/${EPOCH:-epoch1}
              xrun vhs src.run_eval --model $M --adapter $A --questions data/vhs/quant.jsonl --out results/vhs/raw/vhs_s${S}_B_${T}_$L.csv; done ;;
  live_e1)  xrun live src.run_eval --model $M --image_labels --questions data/live/quant.jsonl --out results/live/raw/live_e1_$T.csv ;;
  live_m1)  xrun live src.per_image --model $M --questions data/live/m1_aux.jsonl --out results/live/raw/live_m1_single_$T.csv
            xrun live src.per_image --aggregate --questions data/live/m1_aux.jsonl --single results/live/raw/live_m1_single_$T.csv --out results/live/raw/live_m1_agg_$T.csv ;;
  live_dab) for a in ${ALPHAS:-0.5}; do
              xrun live src.dab --model $M --image_labels --questions data/live/quant.jsonl --alpha $a --base_ratio ${BR:-0.2} --out results/live/raw/live_dab_a${a}_$T.csv; done ;;
  live_eval_*) L=${s#live_eval_}; for S in ${DSEEDS:-1}; do A=ckpt/coco2017_s${S}_B_${T}_$L/${EPOCH:-epoch1}
              xrun live src.run_eval --model $M --image_labels --adapter $A --questions data/live/quant.jsonl --out results/live/raw/live_s${S}_B_${T}_$L.csv; done ;;
esac; done
echo QUEUE_DONE $T
