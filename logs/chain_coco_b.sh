#!/usr/bin/env bash
# coco2017_custom B 연결 (docs/split_coco.md 12절): teacher(train 에 M2)가 끝난 (모델, seed)마다
# B 학습(both, 1 epoch) + val·test 평가 작업 한 줄을 작업 파일 끝에 추가한다.
# 스케줄러(logs/sched_novelty.sh)는 작업 파일을 30초마다 다시 읽으므로, 추가된 작업은 GPU 가 비면 실행된다.
# EXCL: B 학습은 GPU 를 혼자 쓴다 (gradient checkpointing 없이 7B 1문항 ~25GB).
# 판정: 스케줄러가 남긴 teacher 작업 로그(logs/run/teacher_<tag>_s<seed>.log)의 마지막 "END rc=".
#   rc 가 0 이 아니면 추가하지 않고 FAILED 를 남긴다 (사람이 확인). 이미 추가된 작업은 다시 추가하지 않는다 (재시작 안전).
#   모든 (모델, seed)가 추가되거나 FAILED 가 되면 CHAIN_DONE 을 남기고 끝난다.
# 실행 (서버, 레포 루트, 스케줄러와 따로 tmux):
#   JOBS=logs/jobs_coco_m1m2b.txt bash logs/chain_coco_b.sh > logs/run/chain_coco_b.log 2>&1
cd "${REPO:-/workspace/mvlm-hallucination}"
J=${JOBS:-logs/jobs_coco_m1m2b.txt}
PAIRS=${PAIRS:-"qwen2.5-vl-7b:qwen7b qwen2.5-vl-3b:qwen3b internvl3-8b:internvl8b"}
SEEDS=${SEEDS:-"1 2 3"}
NQ=3200      # seed 당 train 문항 수 (teacher 결과가 이보다 적으면 경고만 남긴다)
failed=" "
while true; do
  left=0
  for p in $PAIRS; do
    M=${p%%:*}; T=${p##*:}
    for S in $SEEDS; do
      name=btrain_${T}_s$S
      grep -q "^$name|" "$J" && continue
      [[ $failed == *" $name "* ]] && continue
      rc=$(grep -oE "END rc=[0-9]+" "logs/run/teacher_${T}_s$S.log" 2>/dev/null | tail -1 | cut -d= -f2)
      if [ -z "$rc" ]; then left=$((left+1)); continue; fi
      if [ "$rc" != 0 ]; then
        failed="$failed$name "; echo "$(date +%H:%M) FAILED teacher_${T}_s$S (rc=$rc): 학습 작업을 추가하지 않음"; continue
      fi
      f=results/coco2017_custom/raw/teacher/coco2017_s${S}_teacher_$T.csv
      n=$(( $( [ -f "$f" ] && wc -l < "$f" || echo 1 ) - 1 ))
      [ "$n" -lt $NQ ] && echo "$(date +%H:%M) 경고: $f 문항 $n < $NQ"
      echo "$name|EXCL;DSEEDS=$S SPLITS=\"val test\" bash logs/queue_gen.sh $M $T coco_train_both coco_eval_both" >> "$J"
      echo "$(date +%H:%M) 추가: $name (teacher 문항 $n)"
    done
  done
  [ $left -eq 0 ] && { echo "$(date +%H:%M) CHAIN_DONE"; exit 0; }
  sleep 60
done
