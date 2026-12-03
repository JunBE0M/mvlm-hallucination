# 단일 사진 학생 대조군: 인식만 학습하면 ∀ 집계가 고쳐지는가

- 상태: **코드 작성 완료, 서버 실행 전 (2026-12-01).** 브랜치 `exp/coco2017-single-controls`, 커밋 a2da7af (코드), 8b5f95f (분석 스크립트). CPU 테스트 119 passed.
- 범위(1차): Qwen2.5-VL-7B, 데이터 seed 1, test. `docs/b_controls.md` 1차와 같은 조건이라 그 표에 바로 붙는다.

## 1. 목적
- 질문: 다중 사진 입력과 집계 감독 없이, **단일 사진 존재 질문만 학습**해도 다중 사진 ∀ 판단이 고쳐지는가.
- 닫으려는 반론: "LoRA로 같은 사진·같은 클래스를 fine-tuning하면 다 된다."
  - 지금 있는 답: 다중 사진 정답 SFT(GT·CE .968)는 된다. M2-Mean 학생(.792, β +0.06)은 안 된다.
  - 비어 있는 것: 집계 감독도 다중 입력도 없는 fine-tuning.
- 이 대조군이 **새로 더하는 것은 "fine-tuning이라는 요인의 통제"다.** "인식은 충분하고 집계가 문제"라는 분리 자체는 학습 없이 이미 서 있다 (m1 상한 .986, m1 평균 .849, 바닐라 .749; 7B, seed 3개 평균).

## 2. 사전 확인 (2026-12-01, CPU, 기존 결과 파일)
**단일 사진 인식에 남은 개선 여지** (7B, seed 1, `raw/m1/coco2017_s1_m1_single_*_qwen7b.csv`)

| split | (사진, 클래스) 쌍 | AUC | 정확도 (임계값 0) | 적중 | 거짓 Yes |
|---|---|---|---|---|---|
| train | 11,033 | .997 | 96.8% | 89.5% | 0.1% |
| val | 5,414 | .996 | 96.7% | 89.3% | 0.2% |
| test | 5,551 | .996 | 96.7% | 89.3% | 0.2% |

- 판별력은 천장이다. 남은 여지는 객체 있는 사진의 약 10.5%를 놓치는 것(기준점)뿐이다.
- 그래서 "인식을 개선하면?"이라는 질문은 "기준점을 옮기고 확신도를 키우면?"에 가깝다. 결과를 해석할 때 단일 사진 성능이 실제로 변했는지부터 확인해야 한다 (5절).

**학습 데이터의 사진 노출** (`data/splits/coco2017_seed1/train.jsonl`)

| 항목 | 값 |
|---|---|
| 다중 사진 문항 | 3,200 |
| 사진 노출 합 | 16,000 (객체 있음 8,000 / 없음 8,000) |
| 고유 (사진, 클래스) 쌍 | 11,033 (있음 3,236 / 없음 7,797) |

## 3. "단일 사진 증류"는 배울 것이 거의 없다
- 제안된 단일 사진 증류는 teacher가 **같은 모델의 단일 사진 점수**, 학생 입력이 **같은 단일 사진**이다.
- `src/distill.py`의 손실은 z_s = (m_s − μ_b)/σ_b, z_t = (t − μ_t)/σ_t 이다. 학습 시작 시 m_s = t 이고 두 정규화 기준도 같다. 따라서 **MSE 항은 처음부터 0이다.**
- 남는 신호는 rank 항뿐이다. 이미 맞는 순서의 간격을 더 벌리는 방향이고, MSE 항이 다시 당긴다.
- 결론: 이 학생은 "개별 증거 학습"이 아니라 거의 항등 학습이다. 결과는 바닐라와 같을 가능성이 높다. 넣는다면 M1-Min 학생의 짝(같은 teacher 점수에서 집계와 다중 입력만 뺀 것)이라는 의미로만 쓴다. **선택 항목으로 둔다.**
- 배울 것이 있는 단일 사진 학습은 정답 라벨 SFT 하나다.

## 4. 학생 정의
공통(b와 같게 고정): 7B, LoRA r16·α32·dropout 0.05·7개 모듈, lr 1e-4, 5% warmup 후 코사인, 1 epoch = 400 step, 학습 seed 1. 학습 사진은 b가 본 것과 같은 train 사진·클래스다. 질문은 m1과 같은 `Is there a {obj} in the image? Please answer with Yes or No.`

| 학생 | 목표 | 손실 | 학습 문항 | step × 묶음 | 사진 노출 | 구분 |
|---|---|---|---|---|---|---|
| 단일 SFT (노출 일치) | 정답 토큰 | ce | 16,000 | 400 × 40 | 16,000 | **주 대조군** |
| 단일 SFT (문항 수 일치) | 정답 토큰 | ce | 3,200 | 400 × 8 | 3,200 | 보조 |
| ~~단일 증류 (노출 일치)~~ | 자기 단일 사진 m | both | 16,000 | 400 × 40 | 16,000 | **학습하지 않음** (3절, 2026-12-01 결정) |
| M1-Mean 학생 (다중 사진) | M1 증거의 ∀ 평균 / ∃ max | both | 3,200 | 400 × 8 | 16,000 | 2×2의 마지막 칸 (`paper_story.md` 4절). teacher의 train ∀ AUC .858 |

- 노출 일치: train 문항을 사진별로 풀어 16,000문항으로 만든다. 묶음 40으로 두면 step 수와 lr 스케줄이 b와 같고, step당 사진 수도 같다 (b는 8문항 × 평균 5장).
- 문항 수 일치: 다중 문항마다 사진 한 장을 무작위로 뽑는다 (seed 고정).
- 비교 기준은 이미 있는 다중 사진 CE SFT(.968)다. 손실·라벨이 같고 입력과 집계 감독만 다르다.
- 보고할 학습량: step 수, 문항 수, 사진 노출, 입력 토큰 합, 학습 시간.

## 5. 평가
| 평가 | 내용 | 목적 |
|---|---|---|
| 다중 사진 test | ∀·∃ AUC(N별), 임계값 0 정확도·거짓 Yes, ∀·∃ β | 주 결과 (b_controls 11절 표와 같은 형식) |
| 단일 사진 test | 학생의 m1 단일 사진 AUC·적중·거짓 Yes (`per_image --adapter`) | **조작 확인.** 인식이 실제로 변했는지 |
| 학생 자신의 m1 상한 | 학생의 단일 사진 점수를 min으로 합친 ∀ AUC | 인식 변화가 ∀에 줄 수 있는 최대치 |

- β는 증거를 두 가지로 잰다: 바닐라의 단일 사진 점수(기존 방식)와 학생 자신의 단일 사진 점수. 학생의 사진별 증거가 달라지므로 후자가 공정하다.

## 6. 사전 예측 (P8–P9 확정: 2026-12-01 16:47 한국시간, 학습 전, 커밋 8b5f95f)
번호는 `b_controls.md`의 P4–P7에 이어 붙인다.
- **P8 (주 예측)**: 단일 SFT(노출 일치)의 test ∀ AUC는 b보다 낮다. 바닐라 대비 개선은 +.05 미만이다.
  - 판정: b와의 짝지은 차이의 95% CI 상한 < 0, 그리고 바닐라와의 차이 점추정 < .05.
- **P9**: 단일 SFT의 ∀ β는 평균 근처다. CI 상한 < b의 하한(+1.87).
- **P10**: 단일 증류는 바닐라와 같다. ∀ AUC 차이의 CI가 0을 포함한다. → **판정하지 않는다.** 단일 증류 학생은 학습하지 않기로 했다 (3절).
- **P14 (M1-Mean 학생, 초안, 확정 대기)**: M1-Mean 학생은 평균에 머문다.
  - 판정: test ∀ γ(N=2–8)의 95% CI 하한 > 0.6, 그리고 M1-Min 학생보다 ∀ AUC가 낮다(짝지은 차이의 95% CI 상한 < 0).
  - 근거: M2-Mean 학생 γ 0.94 [0.83, 1.05], M1-Min 학생 γ 0.26 [0.16, 0.35]. teacher의 test ∀ AUC는 N=2 .985 → N=8 .774.
  - 틀리면: 평균을 가르쳐도 학생이 min 쪽으로 간다는 뜻이다. "가르친 규칙대로 배운다"는 주장을 철회하고, 다중 사진 학습 자체의 효과를 따로 본다.
- P11–P13(기존 대조군 학생의 일반화)은 `b_controls.md` 13절에 있다.
- 틀렸을 때
  - P8·P9가 모두 틀림(단일 SFT가 b 수준이고 β도 min 쪽): "집계 감독이 필요하다"는 주장을 철회한다. 단일 사진 감독의 전이가 새 중심이 된다.
  - P8만 틀림(AUC는 오르고 β는 평균): 증거 판독과 집계 연산자가 따로 움직인다는 결과로 보고한다.

## 7. 결과별 해석
| 결과 | 의미 |
|---|---|
| ∀ AUC 거의 불변, β 평균 | fine-tuning 자체로는 안 고쳐진다. 필요한 것은 집계 감독이다 |
| ∀ AUC 소폭 상승, β 평균 | 증거가 선명해져도 집계 방식은 그대로다 |
| ∀ AUC·β 모두 b 수준 | 명시적 집계 감독의 필요성을 다시 본다 |
| 단일 사진 성능이 변하지 않음 | 조작이 걸리지 않았다. 대조군으로 해석하지 않는다 |

- 예상되는 반론: "단일 SFT가 실패한 것은 입력 분포(단일 대 다중)가 달라서다." 이에 대한 답은 M2-Mean 학생이다. 다중 입력에서 올바른 사진별 증거를 주고 연산자만 평균으로 두면 실패한다 (.792, β +0.06).

## 8. 코드 변경 (2026-12-01 승인, 커밋 a2da7af)
`src/distill.py`의 학습 루프는 고치지 않아도 된다. 단일 사진 문항은 양화사가 없어 ∃ 계열로 분류되고, 사진이 한 장이라 max = 그 사진의 점수가 된다.

1. **새 파일 `src/single_train.py`** (CPU): train.jsonl과 train m1 단일 사진 csv에서 다음 둘을 만든다.
   - 단일 사진 학습 문항 jsonl (N=1, 질문·정답·사진 경로). 노출 일치 16,000 / 문항 수 일치 3,200.
   - 같은 문항의 teacher 형식 csv (`qid, qtype, N, m_list, m_full`). `distill.py`가 문항 목록·순서·정규화 기준을 여기서 읽는다.
2. **`logs/queue_gen.sh`**: 학습 단계 `coco_single_<종류>`, 학생의 단일 사진 평가 단계. 다중 사진 평가는 기존 `coco_eval_<이름>`을 그대로 쓴다.
3. **`tests/test_single_train.py`** (CPU): 문항 수, 라벨 균형(8,000 / 8,000), 사진이 train 밖으로 나가지 않는지, teacher csv가 `teacher_table`을 통과하는지.
4. `src/distill.py` docstring에 단일 사진 사용법 한 줄.

## 9. 계산 자원 (추정)
- 근거: 다중 CE SFT 학습 step당 5.2초, b 계열 7.8초 (`b_controls.md` 11절). 단일 사진 묶음 40은 사진 수가 같아 비슷하다고 본다.

| 작업 | GPU 시간 (7B, seed 1) |
|---|---|
| 단일 SFT 2종 학습 | 약 0.8 |
| 단일 증류 학습 (선택) | 약 1.0 |
| 다중 사진 test 평가 × 3 | 약 0.6 |
| 단일 사진 test 평가 × 3 | 약 0.9 |
| 합 | 약 3–3.5 |

- train m1 단일 사진 점수는 이미 있다 (`coco2017_s1_m1_single_train_qwen7b.csv`). 새로 계산할 teacher가 없다.
- VRAM: 단일 사진 입력이라 다중 학습(46.9GB)보다 작다.

## 10. 순서
1. 예측 P8–P10 확정 (시각·커밋 기록).
2. 코드 작성 → `pytest -m "not gpu"` 통과 → 스모크 (`--max_steps 3`).
3. 서버: 학습 → test 평가. 결과 csv는 끝나는 대로 받는다.
4. 로컬 분석 → `b_controls.md` 11절 표에 행 추가, 예측 판정.
5. 대조군을 3개 모델 × seed 3으로 확장할 때 주 대조군(단일 SFT 노출 일치)을 함께 넣는다.

## 11. 서버 실행 순서 (7B, seed 1. 1번 = 기존 학생 평가, 2번 = 새 학생 학습과 평가)
모든 명령은 서버의 레포 루트(`/workspace/mvlm-hallucination`)에서, 파이썬 환경을 켠 상태로 실행한다. `<포트>`, `<IP>`는 인스턴스 값으로 바꾼다.

**가. 준비**
```bash
git fetch origin && git checkout exp/coco2017-single-controls && git pull
python -m pytest -m "not gpu" -q            # 119 passed
ls ckpt | grep s1_B_qwen7b                   # both_gt, both_m1min, both_m2mean, ce 가 있어야 한다
ls train2017 | wc -l; ls val2017 | wc -l     # val 문항은 train2017, 나머지 평가는 val2017 사진을 쓴다
```
- 학생 가중치가 없으면 로컬에서 올린다: `rsync -avz -e "ssh -p <포트>" ckpt/coco2017_s1_B_qwen7b_{both_gt,both_m1min,both_m2mean,ce} root@<IP>:/workspace/mvlm-hallucination/ckpt/`
- 새 인스턴스면 먼저 `bash setup.sh`, `bash logs/fetch_train2017.sh`, 모델 내려받기.

**나. 새 코드 동작 확인 (3 step, GPU 0, 약 5분)**
```bash
python -m src.single_train --train_q data/splits/coco2017_seed1/train.jsonl --single results/coco2017_custom/raw/m1/coco2017_s1_m1_single_train_qwen7b.csv --kind exp --seed 1 --out_q /tmp/sq.jsonl --out_teacher /tmp/st.csv
CUDA_VISIBLE_DEVICES=0 python -m src.distill train --model qwen2.5-vl-7b --teacher /tmp/st.csv --train_q /tmp/sq.jsonl --loss ce --group 40 --seed 1 --max_steps 3 --out_dir /tmp/smoke_single
CUDA_VISIBLE_DEVICES=0 python -m src.distill train --model qwen2.5-vl-7b --teacher results/coco2017_custom/raw/teacher/coco2017_s1_teacher_qwen7b.csv --train_q data/splits/coco2017_seed1/train.jsonl --loss both --teacher_rule m1mean --teacher_m1 results/coco2017_custom/raw/m1/coco2017_s1_m1_agg_train_qwen7b.csv --seed 1 --max_steps 3 --out_dir /tmp/smoke_m1mean
cat /tmp/smoke_single/train_log.csv /tmp/smoke_m1mean/train_log.csv     # 각 3줄, loss 가 숫자(nan 아님)
```
- 첫 줄 출력이 `kind exp: 16000 single-image questions (Yes 8000 / No 8000), 11033 unique`여야 한다.

**다. 본 실행 (tmux 창 4개, GPU 한 장에 한 줄. 1번이 끝나면 같은 GPU에서 2번이 이어진다)**
```bash
Q="bash logs/queue_gen.sh qwen2.5-vl-7b qwen7b"; export DSEEDS=1; ALL="val test test_extN test_unseen"; GEN="val test_extN test_unseen"
CUDA_VISIBLE_DEVICES=0 bash -c "SPLITS='$GEN' $Q coco_eval_both_m1min; $Q coco_single_exp; SPLITS='$ALL' $Q coco_eval_single_exp; SPLITS=test $Q coco_m1s_single_exp" > logs/run/ctrl2_gpu0.log 2>&1
CUDA_VISIBLE_DEVICES=1 bash -c "SPLITS='$GEN' $Q coco_eval_both_gt;    $Q coco_single_cnt; SPLITS='$ALL' $Q coco_eval_single_cnt; SPLITS=test $Q coco_m1s_single_cnt" > logs/run/ctrl2_gpu1.log 2>&1
CUDA_VISIBLE_DEVICES=2 bash -c "SPLITS='$GEN' $Q coco_eval_ce;         $Q coco_ctrl_m1mean; SPLITS='$ALL' $Q coco_eval_both_m1mean" > logs/run/ctrl2_gpu2.log 2>&1
CUDA_VISIBLE_DEVICES=3 bash -c "SPLITS='$GEN' $Q coco_eval_both_m2mean" > logs/run/ctrl2_gpu3.log 2>&1
```
- 예상 시간: GPU 0 약 2.5–3시간(노출 일치 학습이 가장 김), GPU 1 약 2시간, GPU 2 약 2.2시간, GPU 3 약 40분.
- 학습은 GPU를 혼자 쓴다. 같은 GPU에 다른 작업을 얹지 않는다.

**라. 서버를 끄기 전 확인**
```bash
grep -h "END rc=" logs/run/ctrl2_gpu*.log | sort | uniq -c        # 전부 rc=0
grep -c QUEUE_DONE logs/run/ctrl2_gpu*.log                         # 4 / 4 / 3 / 1
for f in results/coco2017_custom/raw/b/coco2017_s1_B*_qwen7b_{single_exp,single_cnt,both_m1mean,both_m1min,both_gt,ce,both_m2mean}.csv; do echo "$(($(wc -l < $f) - 1)) $f"; done
sha256sum results/coco2017_custom/raw/b/coco2017_s1_B*_qwen7b_*.csv ckpt/coco2017_s1_B_qwen7b_{single_exp,single_cnt,both_m1mean}/epoch1/* > logs/run/ctrl2_sha_server.txt
```
- 파일은 32개가 나와야 한다: 학생 7개 × 4 split(`B_e1_*`) = 28, 단일 SFT 2개의 단일 사진 판독(`Bm1_single_test`, `Bm1_agg_test`) = 4.
- 행 수: val 1,600 / test 1,600 / test_extN 1,200 / test_unseen 800 / `Bm1_single_test` 5,551 / `Bm1_agg_test` 1,600.

**마. 받기 (로컬에서)**
```bash
rsync -avz -e "ssh -p <포트>" root@<IP>:/workspace/mvlm-hallucination/results/coco2017_custom/ ./results/coco2017_custom/
rsync -avz -e "ssh -p <포트>" root@<IP>:/workspace/mvlm-hallucination/logs/run/ ./logs/run/
rsync -avz -e "ssh -p <포트>" root@<IP>:/workspace/mvlm-hallucination/ckpt/coco2017_s1_B_qwen7b_single_exp root@<IP>:/workspace/mvlm-hallucination/ckpt/coco2017_s1_B_qwen7b_single_cnt root@<IP>:/workspace/mvlm-hallucination/ckpt/coco2017_s1_B_qwen7b_both_m1mean ./ckpt/
```
- **새 학생 가중치 3개는 git에 없다. 받지 않고 서버를 끄면 다시 학습해야 한다.**
- 받은 뒤 로컬에서 같은 `sha256sum`을 돌려 `logs/run/ctrl2_sha_server.txt`와 비교한다.

**바. 분석 (로컬, CPU)**
```bash
python scripts/judge_controls.py <out_dir>           # ∀·∃ AUC, b 기준 짝지은 차이, β, 임계값 0 정확도 (test)
python scripts/delta_gamma_beta.py <out_dir>         # N별 Δ, γ (큰 N 포함), 넓힌 β
python scripts/calibrate_all.py <out_dir>            # val 로 고른 임계값을 모든 학생에
```
- 큰 N·처음 보는 클래스의 짝지은 차이와 단일 사진 조작 확인은 결과를 받은 뒤 스크립트에 split 인자를 더해 계산한다.

## 12. 실행 기록 (2026-12-01, 서버 RTX 4090 48GB × 4, 새 인스턴스)
- 준비 16:55–17:04 (한국시간): 레포 8b5f95f, 패키지, val2017 5,000장, train2017 23,995장, 7B 모델, 학생 가중치 4개(해시 로컬과 일치).
- 걸린 문제: 모델 내려받기가 인증서 오류로 실패했다(파이썬 환경이 시스템 인증서 묶음을 찾지 못함). `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`를 지정해 해결했다. 실행 스크립트에도 같은 환경변수를 넣었다.
- 실행 전 확인
  - CPU 테스트: 104 passed, 15 skipped. 건너뛴 것은 모두 3B 모델 설정 파일이 서버에 없어서이고 이번 변경과 무관하다 (로컬은 119 passed).
  - 3 step 동작 확인: 단일 SFT(노출 일치) 약 9.3초/step, VRAM 20.8GB. M1-Mean 학생 정상.
  - 환경 재현: M1-Min 학생을 test 앞 24문항에 다시 평가해 기존 결과와 m이 소수 넷째 자리까지 같았다.
- 본 실행 시작 17:09. 11절 "다"의 순서를 바꿨다: 가장 긴 학습을 먼저 시작해 전체 시간을 줄였다. 작업 내용은 같다.

| GPU | 순서 | 예상 종료 (한국시간) |
|---|---|---|
| 0 | 단일 SFT(노출 일치) 학습 → 4개 split 평가 → 단일 사진 판독 | 19:20쯤 |
| 1 | M1-Mean 학생 학습 → 4개 split 평가 | 18:50쯤 |
| 2 | 단일 SFT(문항 수 일치) 학습 → 4개 split 평가 → 단일 사진 판독 → M2-Mean 학생 일반화 평가 | 19:05쯤 |
| 3 | M1-Min, CE, GT 학생 일반화 평가 | 19:00쯤 |

- 로그: 서버 `logs/run/ctrl2_gpu{0,1,2,3}.log`. 실행 스크립트: 서버 `/workspace/ctrl2_gpu.sh` (레포 밖).
- 실측 속도: 단일 SFT(문항 수 일치) 1.7초/step, 평가 0.35초/문항.

## 13. 결과 (7B, seed 1, 2026-12-01. 전체 표는 `b_controls.md` 14절)
다중 사진 ∀ (test)
| 학생 | ∀ AUC | N=2 → N=8 | γ [95% CI] | ∀ β [95% CI] | 바닐라 대비 | b 대비 |
|---|---|---|---|---|---|---|
| 바닐라 | .748 | .861 → .660 | 1.05 [0.89, 1.22] | −0.08 [−0.19, +0.06] | — | −.169 |
| 단일 SFT (문항 수 일치) | .728 | .855 → .636 | 1.28 [1.11, 1.46] | −0.11 [−0.25, +0.08] | −.020 [−.030, −.010] | −.188 |
| 단일 SFT (노출 일치) | .768 | .893 → .674 | 1.07 [0.92, 1.22] | 0.00 [−0.11, +0.14] | +.020 [+.014, +.026] | −.149 [−.171, −.124] |
| M1-Mean 학생 | .814 | .974 → .698 | 0.98 [0.90, 1.07] | 0.00 [−0.06, 0.00] | +.066 [+.046, +.086] | −.103 |
| M1-Min 학생 (참고) | .971 | .991 → .951 | 0.26 [0.16, 0.35] | +3.33 | +.223 | +.054 |

단일 사진 판독 (조작 확인, test의 고유 (사진, 클래스) 쌍 5,551개)
| 모델 | AUC | 정확도 | 적중 | 거짓 Yes | 객체 있는 사진의 평균 m | 자기 단일 사진 점수의 min으로 합친 ∀ AUC | 평균으로 합친 ∀ AUC |
|---|---|---|---|---|---|---|---|
| 바닐라 | .9964 | 96.7% | 89.3% | 0.2% | +5.6 | .989 | .856 |
| 단일 SFT (문항 수 일치) | .9974 | 98.0% | 97.4% | 1.8% | +9.9 | .993 | .908 |
| 단일 SFT (노출 일치) | .9972 | 98.3% | 96.8% | 1.1% | +9.2 | .992 | .901 |

- **조작은 걸렸다.** 단일 사진 적중이 89%에서 97%로 오르고 점수 간격이 커졌다. 그런데 다중 사진 ∀는 바닐라와 같다(±.02). 인식을 더 학습시켜도 집계는 바뀌지 않는다.
- 학생 자신의 단일 사진 점수를 min으로 합치면 .992–.993이다. 학생은 사진별 증거를 갖고 있으면서 다중 사진 입력에서는 쓰지 못한다. 바닐라와 같은 모양이다.
- β를 학생 자신의 단일 사진 점수로 재도 평균 근처다: 노출 일치 −0.19 [−0.34, −0.06], 문항 수 일치 −0.33 [−0.44, −0.19].
- 부작용: 임계값 0에서 다중 사진 ∀의 거짓 Yes가 25%에서 67–81%로 늘었다(단일 사진에서 Yes를 더 잘 내게 된 것이 그대로 옮겨옴). val에서 임계값을 고르면 ∀ 정확도는 65–70%로 바닐라(66%)와 같다. ∃ 재현율은 77%에서 91–93%로 올랐다.
- 큰 N과 처음 보는 클래스에서도 같다: ∀ AUC .592–.621 / .712–.726 (바닐라 .608 / .715).

예측 판정
| 예측 | 내용 | 결과 | 판정 |
|---|---|---|---|
| P8 | 단일 SFT(노출 일치)는 b보다 낮고 바닐라 대비 +.05 미만 | b 대비 −.149 [−.171, −.124], 바닐라 대비 +.020 | 맞음 |
| P9 | 단일 SFT의 ∀ β는 평균 근처 (CI 상한 < +1.87) | 0.00 [−0.11, +0.14] | 맞음 |
| P10 | (단일 증류) | 학습하지 않음 | 판정 없음 |
| P14 | M1-Mean 학생은 평균에 머묾 (γ 하한 > 0.6, M1-Min보다 낮음) | γ 0.98 [0.90, 1.07], M1-Min 대비 −.157 [−.176, −.136] | 맞음 |

- P14는 16:47에 초안으로 적었고 사용자 확정 없이 그 문구로 판정했다. 실행 전에 기록된 문구다.
- 학습 시간과 VRAM: 단일 SFT(노출 일치) 52분 / 20.0GB, 단일 SFT(문항 수 일치) 11분 / 19.3GB, M1-Mean 학생 50분 / 43.0GB.

결론: 7절의 첫 줄에 해당한다. **fine-tuning 자체로는 고쳐지지 않는다. 필요한 것은 집계 감독이다.** 그리고 가르친 집계 규칙이 평균이면 다중 사진으로 학습해도 평균에 머문다.
