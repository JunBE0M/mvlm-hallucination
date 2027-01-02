# 자유 형식 CoT, Open Images, Visual Haystacks의 모델 확장 (설계, 실행 전 기록 2027-01-02 18:00 한국시간)

- 상태: **실행 전.** 새 추론 결과는 하나도 보지 않았다. 예측 P269–P282.
- 이유: 세 실험이 Qwen2.5-VL-7B 한 모델로만 되어 있다 (자유 형식 CoT, Open Images와 Visual Haystacks의 학생 평가). 본문의 다른 실험은 3개 이상의 모델이다.
- 범위 (사용자 결정 2027-01-02): 아래 세 항목. 새 학습은 없다 (추론과 분석만).
- 하지 않는 것: CoT의 분할 2·3, 구조화 CoT·정답 판정 주입의 추가 실행, Open Images의 CE SFT·M1 학생, Visual Haystacks의 사진별 분해·DAB·다른 학생, 새 학습.

| # | 항목 | 지금 | 넓힌 뒤 | 실행 | GPU-시간 (추정) |
|---|---|---|---|---|---|
| E1 | 자유 형식 CoT (29절) | 7B, 분할 1 | + InternVL3-8B, Qwen3-VL-8B, Gemma 4 12B (분할 1) | 모델 3 × (개발 표본 80문항 + 본 평가 800문항) | 약 5.8 |
| E2 | Open Images의 학생 (28절) | 7B 학생 2개 | + 3B·InternVL3의 min-target·mean-target, 3B 바닐라 | 18회 | 약 4.1 |
| E3 | Visual Haystacks (14절) | 7B | + 3B·InternVL3의 바닐라·min-target·mean-target | 6회 | 약 1.0 |

이름: min-target = b = M2-Min 학생 (`both`), mean-target = M2-Mean 학생 (`both_m2mean`). 절 번호는 `results_tables.md`의 것이다.

## 1. 이 기록 전에 본 것 (예측이 아니다)

자유 형식 CoT
- 7B의 결과 전부 (29절): 800문항 모두 자연 완료. 정확도 D .682, Z .711 (차이 +.029 [−.005, +.061]). 정확도 N=2 → N=8 .820 → .630, AUROC .849 → .683. N=8에서 사진별 분해 기준선과의 차이 −.306 [−.381, −.236]. 없는 사진을 글에 "없다"고 적고도 Yes로 답한 비율 0.0 / 2.0 / 14.0 / 38.9% (N = 2 / 4 / 6 / 8, 사후 관찰).
- 3B·7B·InternVL3의 구조화 CoT와 정답 판정 주입 (27절). InternVL3: 구조화 CoT의 All AUROC .774 (직접 답 .797), 정확도 63.2%, All의 줄 단위 판정 적중 83.8%, 집계 일치율 55.4%. 정답 판정 주입의 All 정답 No 정확도 96 / 8 / 6 / 0%.
- 새 세 모델의 직접 답 (D. 분할 1 test의 All 800문항, logit 기반 판정)

| 모델 | 정확도 (N = 2 / 4 / 6 / 8) | AUROC (N=2 → N=8) | γ | N=8 거짓 Yes / 거짓 No | 사진별 분해 기준선 N=8 |
|---|---|---|---|---|---|
| InternVL3-8B | .680 (.880 / .655 / .615 / .570) | .797 (.962 → .691) | 1.43 | .760 / .100 | .987 |
| Qwen3-VL-8B | .776 (.895 / .810 / .725 / .675) | .867 (.955 → .764) | 0.53 | .170 / .480 | .984 |
| Gemma 4 12B | .685 (.835 / .720 / .600 / .585) | .783 (.930 → .703) | 0.90 | .690 / .140 | .969 |

Open Images
- 바닐라 3개(7B, InternVL3, Gemma 4)의 결과 전부와 7B 학생 2개 (28절). 7B의 All AUROC 차이: min − mean +.055 [+.047, +.064], min − 바닐라 +.064 [+.052, +.075], mean − 바닐라 +.008 [+.000, +.017]. NotAll의 min − 바닐라 +.065 [+.053, +.077].
- COCO test 분할 1의 min − mean (18절): 3B +.102 [+.083, +.121], InternVL3 +.089 [+.073, +.106].
- MIHBench single_cx 분할 1 (21절): min − mean 3B −.012 [−.035, +.009], InternVL3 +.040 [+.026, +.057]. min − 바닐라 3B +.050, InternVL3 +.059.
- COCO 극성 세트의 NotAll (44절, 분할 3개): min − 바닐라 3B +.105, InternVL3 +.152.

Visual Haystacks
- 7B의 결과 전부 (14절). All AUROC: 바닐라 .838 / .803 / .744 (N = 5 / 10 / 20), 전체 .811. min − 바닐라 +.026 [+.014, +.039], mean − 바닐라 +.006 [−.001, +.015], min − mean +.020 [+.010, +.030].

보지 않은 것: 새 세 모델의 자유 형식 CoT 출력, 3B의 Open Images 결과 전부, 3B·InternVL3 학생의 Open Images 결과, 3B·InternVL3의 Visual Haystacks 결과 전부.

## 2. E1: 자유 형식 CoT, 모델 3개

### 2-1. 설정 (7B의 실험 B와 같다. `final_verification.md` 3절·6절)

| 항목 | 설정 |
|---|---|
| 모델 | InternVL3-8B, Qwen3-VL-8B, Gemma 4 12B |
| 문항 | COCO test 분할 1의 All 800문항 (N = 2·4·6·8, 정답 Yes 400 + No 400). 7B와 같은 문항 |
| 프롬프트 | `src/cot_eval.py`의 Z 그대로: 질문 + ` Think step by step, then end with 'Final answer: Yes' or 'Final answer: No'.` 모델별로 고치지 않는다 |
| chat template | 직접 답 평가와 같은 호출 (`chat_text`) |
| 디코딩 | 탐욕적 (do_sample=False). 반복 벌점 같은 나머지 값은 모델 기본 생성 설정을 그대로 두고 기록한다 |
| 점수 | 모델이 쓴 `Final answer:` 바로 다음 토큰의 logit(` Yes`) − logit(` No`). 쓰지 않았으면 붙여 읽되 따로 집계한다 |
| 비교 | 같은 800문항의 직접 답 D (기존 결과), 사진별 분해 기준선 (기존 결과, min 집계) |

- 생성 상한 (모델마다, 본 평가 전에 고정): 개발 표본은 COCO val 분할 1의 All 문항 가운데 N마다 처음 10쌍 (80문항)이다. 상한 1,024로 한 번 생성한다. 512토큰 안에 자연 완료된 문항이 전체 95% 이상이고 N=8에서 90% 이상이면 512, 아니면 1,024에서 같은 기준을 채우면 1,024, 둘 다 아니면 그 모델은 본 평가를 하지 않고 개발 표본 결과만 보고한다 (`scripts/cot_long_pick.py`, 7B와 같은 규칙).
- 비용 관문: 개발 표본으로 추정한 본 평가가 모델당 4.0 GPU-시간을 넘으면 그 모델은 시작하지 않고 보고한다 (7B 때는 3.0. Gemma 4가 느려 4.0으로 둔다).
- 점수 읽기 자리 점검 (모델마다): 자연 완료 문항에서 logit 판정(m > 0)과 모델이 쓴 답의 일치율이 98% 이상이어야 한다 (P94와 같은 기준). 못 미치면 그 모델의 AUROC와 γ는 보고하지 않는다. 정확도는 모델이 쓴 답으로 내므로 그대로 쓴다. 그 모델의 P270은 정확도 기준만으로 판정하고 그 사실을 적는다.
- 지표 (7B와 같다): 자연 완료율과 절단율, 전체 문항 정확도 (자연 완료가 아닌 문항은 오답), 자연 완료 문항의 정확도·거짓 Yes·거짓 No·AUROC·γ, 모두 N별. 자연 완료와 붙여 읽은 결과를 한 지표로 섞지 않는다. CI는 정확도와 AUROC가 문항 재추출, γ와 짝지은 차이가 최소 쌍 재추출, 2,000회.
- 글 판별 (P273): 생성 글의 줄을 사진 순서에 대응시키고, 자연 완료된 정답 No 문항에서 없는 사진의 줄에 부정 표현이 있는지 본다.
  - 줄 대응: 줄 머리가 번호(`3.`, `3)`)이거나 `Image 3` / `Picture 3` / `Photo 3` (앞의 목록 기호와 `**`는 무시)이면 그 번호의 사진 줄로 본다. 같은 번호가 여러 번 나오면 처음 것. 앞의 것은 29-1절의 규칙이고 뒤의 것은 다른 모델의 글 형식에 대비해 지금 더했다.
  - 부정 표현: no, not, without, absent, none, neither, nor, lack(s), lacking, missing, n't (29-1절과 같다).
  - 규칙을 넓혀도 7B의 값은 그대로다 (부정 표현을 적은 문항 83 / 99 / 100 / 95, 그중 최종 Yes 0 / 2 / 14 / 37. 확인함).
  - 결과를 본 뒤 규칙을 바꾸지 않는다. 모델마다 N=8의 거짓 Yes 가운데 처음 20건(qid 순)을 직접 읽어 규칙의 판별이 맞는지 센 값을 함께 적는다.

### 2-2. 사전 예측

"세 모델" = InternVL3-8B, Qwen3-VL-8B, Gemma 4 12B. 본 평가를 시작하지 못한 모델은 그 사실을 적고 세지 않는다.

| 번호 | 예측 | 맞음의 기준 | 판정 불가 | 확신 | 예상 크기 |
|---|---|---|---|---|---|
| **P269 (완료)** | 고른 상한에서 끝까지 쓴다 | 본 평가를 시작한 모델 모두 자연 완료율이 전체 95% 이상이고 N=8에서 90% 이상 | 본 평가를 시작한 모델이 없음 | 중간 이상 | — |
| **P270 (주: 희석이 남는다)** | 자유 형식 CoT로도 사진 수에 따른 하락이 남는다 | 세 모델 중 2개 이상에서, 자연 완료 문항의 정확도가 N=2보다 N=8에서 8%p 이상 낮고 (차이의 CI 하한 > 0) AUROC도 .05 이상 낮다 (P118과 같은 기준) | 모델별: N=2 또는 N=8의 자연 완료율 80% 미만. 판정 가능한 모델이 2개 미만이면 전체 판정 불가 | InternVL3 높음, Gemma 4 중간, Qwen3-VL 중간 | 정확도 하락 InternVL3 .15 ~ .30, Gemma 4 .08 ~ .25, Qwen3-VL .08 ~ .20 |
| **P271 (기준선에 못 미친다)** | 사진을 따로 묻는 기준선보다 낮다 | 세 모델 모두 N=8의 자연 완료 문항에서 CoT의 All AUROC가 같은 문항의 사진별 분해 기준선보다 .05 넘게 낮다 (짝지은 차이의 CI 상한 < −.05. P119의 AUROC 기준과 같다). 한 모델이라도 못 채우면 틀림 | 모델별: N=8의 자연 완료율 80% 미만이거나 점수 읽기 자리 점검 미달. 못 채운 모델은 없는데 판정 불가 모델이 있으면 전체 판정 불가 | 중간 이상 | 차이 −.10 ~ −.30 |
| **P272 (정확도)** | CoT가 직접 답보다 정확한 모델이 있다 | 전체 문항 정확도의 짝지은 차이 (Z − D)의 CI 하한 > 0인 모델이 1개 이상 | 자연 완료율 80% 미만인 모델은 세지 않음. 세는 모델이 없으면 판정 불가 | 중간 | Gemma 4 +.05 ~ +.15, Qwen3-VL +.00 ~ +.08, InternVL3 −.03 ~ +.08 |
| **P273 (적고도 무시한다)** | 없는 사진을 글에 "없다"고 적고도 Yes로 답하는 일이 사진이 많을수록 잦다 | 판정 가능한 모델 중 2개 이상에서, 정답 No 문항 가운데 없는 사진 줄에 부정 표현을 적은 문항의 최종 Yes 비율이 N=2보다 N=8에서 10%p 이상 높다 | 모델별: 사진마다 줄을 모두 대응시킨 문항이 정답 No 문항의 80% 미만이거나, N=2 또는 N=8에서 부정 표현을 적은 문항이 30개 미만. 판정 가능한 모델이 2개 미만이면 전체 판정 불가 | 중간 이하 (7B 한 모델의 사후 관찰이 근거다) | InternVL3 +.15 ~ +.50, 나머지 +.00 ~ +.30 |

- 예측하지 않고 그대로 보고하는 것: γ와 평균 Δ, 전체 AUROC, N=8의 거짓 Yes와 거짓 No 가운데 어느 쪽이 많은가 (7B에서 P120이 틀렸다), 생성 길이, 비용 (문항 수, 디코딩 걸음 수, 생성 시간과 점수 읽기 시간), 개발 표본 결과.
- 근거: 사진마다의 판독이 맞아도 오류가 쌓이면 "모두 있음" 문항의 정확도는 N과 함께 내려간다 (사진당 적중 .95면 N=8에서 약 .66). InternVL3는 구조화 CoT에서 판정을 쓰고도 최종 답이 따르지 않았다 (집계 일치율 55.4%). Qwen3-VL과 Gemma 4는 글로 쓴 추론의 자료가 없어 확신이 낮다.

### 2-3. 결과 사용 규칙 (실행 전 고정)

| 결과 | 문장 |
|---|---|
| P270의 모델별 기준을 채운 모델 k개 (7B 포함 4개 중) | "시험한 4개 모델 중 k개에서 자유 형식 CoT로도 사진 수에 따른 하락이 남는다." 모델 이름을 적는다 |
| 어떤 모델에서 희석이 크게 준다 (자연 완료 문항의 N=8 정확도가 N=2와 5%p 이내이고 N=8의 All AUROC ≥ .93) | 그 모델의 결과를 그대로 싣고 "모델에 따라 다르다"고 쓴다. 그 모델에 대해서는 주장을 "바로 답할 때 나타나는 집계 행동"으로 좁힌다 |
| 정확도는 오르지만 하락은 남는다 | 둘을 나눠 적는다 (수준은 오르고 사진 수에 따른 하락은 남음) |
| 자연 완료율이 낮다 | 완료율 자체를 결과로 보고하고, 완료된 문항의 값은 범위를 밝혀 참고로만 싣는다 |

- 네 모델(7B 포함)을 한 표에 모두 싣는다. 모델을 빼지 않는다.
- 쓰지 않는 표현: "CoT로 해결된다", "CoT는 효과가 없다", "모든 모델에서". 프롬프트 하나, 분할 하나의 결과라는 것을 한계에 적는다.
- 7B의 기존 결과와 판정(P116–P120)은 바꾸지 않는다.
- 밝혀 둘 것: Gemma 4에는 1,024토큰 창을 쓰는 층이 있다 (N=8의 입력은 약 2,150토큰). Qwen3-VL은 직접 답의 희석이 약하다 (γ 0.53).

## 3. E2: Open Images의 학생, 3B와 InternVL3

### 3-1. 실행 18회 (추론만. 7B와 같은 명령)

| 모델 | 대상 | 문항 | 회수 |
|---|---|---|---|
| InternVL3-8B | min-target, mean-target (COCO 분할 1 체크포인트) | 주 문형 seed 1·2·3 | 6 |
| Qwen2.5-VL-3B | 바닐라 | 주 문형 seed 1·2·3 | 3 |
| Qwen2.5-VL-3B | 바닐라 | 문장 이해 점검 seed 1·2·3 | 3 |
| Qwen2.5-VL-3B | min-target, mean-target (COCO 분할 1 체크포인트) | 주 문형 seed 1·2·3 | 6 |

- 명령: `env COMPUTE_LOG=results/openimages/compute/runs.csv python -m src.track src.run_eval --model {모델} [--adapter ckpt/coco2017_s1_B_{tag}_{both|both_m2mean}/epoch1] --questions data/openimages/oi_s{S}_{main|extreme}.jsonl --out results/openimages/raw/oi_s{S}_{main|extreme}_{e1|B}_{tag}[_{both|both_m2mean}].csv`
- 문항과 사진은 28절과 같다 (12개 클래스, 사진 5,340장, 대상마다 5,760문항). InternVL3의 바닐라는 기존 결과를 쓴다.
- 학생은 Open Images로 학습하지 않았다. 7B와 같이 COCO 분할 1 체크포인트 하나를 쓰고 문항 seed만 3개다.
- 3B의 단일 사진 판독(사진별 분해 기준선)은 돌리지 않는다. 3B 바닐라는 28절의 모델 판정(R1–R3, P114)에 넣지 않고, 칸별 판정과 문장 이해 점검(모두 있음 대 모두 없음의 AUROC ≥ .95)만 같은 기준으로 보고한다.
- 분석: 28절의 학생 표와 같은 계산이다 (`scripts/openimages_analysis.py`의 함수를 부른다. AUROC의 짝지은 차이는 문항 재추출 2,000회).
- 재현 관문: 같은 코드에 7B를 넣으면 28절의 값(min − mean +.055, min − 바닐라 +.064, mean − 바닐라 +.008, NotAll의 min − 바닐라 +.065)이 나와야 한다.

### 3-2. 사전 예측

| 번호 | 예측 | 맞음의 기준 | 확신 | 예상 크기 |
|---|---|---|---|---|
| **P274 (주)** | min-target 학생은 Open Images의 All에서 바닐라보다 높다 | 두 모델 모두 All AUROC의 짝지은 차이 (min − 바닐라) CI 하한 > 0 | 중간 이상 | InternVL3 +.03 ~ +.08, 3B +.02 ~ +.08 |
| **P275** | InternVL3에서 min-target이 mean-target보다 높다 | All AUROC의 짝지은 차이 (min − mean) CI 하한 > 0 | 중간 이상 | +.02 ~ +.06 |
| **P276** | 3B에서 min-target이 mean-target보다 높다 | 같은 기준 | 낮음 (3B는 MIHBench에서 −.012 ~ +.004였다) | −.01 ~ +.04 |
| **P277** | 본 적 없는 NotAll 문형에서도 min-target이 바닐라보다 높다 | 두 모델 모두 NotAll AUROC의 짝지은 차이 (min − 바닐라) CI 하한 > 0 | 중간 | +.02 ~ +.10 |
| **P278** | Any와 None은 그대로다 | 8칸(모델 2 × 학생 2 × 칸 2) 모두 AUROC(학생) ≥ AUROC(바닐라) − .01 | 중간 | — |
| **P279** | min 목표의 이득은 COCO보다 작다 | 두 모델 모두 All의 min − mean이 COCO test 분할 1의 값(3B +.102, InternVL3 +.089)보다 작다 (점추정) | 중간 이상 | — |

- 예측하지 않고 그대로 보고하는 것: mean − 바닐라, 학생의 γ, 3B 바닐라의 칸별 판정, 임계값 0의 Yes 비율, COCO val 임계값의 전이.

### 3-3. 결과 사용 규칙

- 세 모델(7B 포함) × 대상 3개 × 네 칸을 맞든 틀리든 모두 싣는다.
- "min 목표의 이점이 Open Images에서도 남는다"는 min − mean의 CI 하한 > 0인 모델 수로 쓴다 ("3개 중 k개"). P276이 틀리면 3B는 "옮겨지지 않는다"로 적는다 (MIHBench의 3B와 같은 종류의 한계).
- 학생 2개와 바닐라의 비교일 뿐이다. CE SFT 대비 우위는 주장하지 않는다 (CE SFT의 Open Images 평가는 없다). min-target은 통제 실험의 역할이다.
- 28절의 전체 판정(부분 재현)과 P106–P115는 바꾸지 않는다.
- 쓰지 않는 표현: "Open Images에서 환각이 줄었다", "COCO와 같은 수치", "모든 데이터에서 성립한다".

## 4. E3: Visual Haystacks, 3B와 InternVL3

### 4-1. 실행 6회 (추론만. 7B와 같은 명령)

- 모델 2개 × 대상 3개 (바닐라, min-target, mean-target. COCO 분할 1 체크포인트).
- 명령: `env COMPUTE_LOG=results/vhs/compute/runs.csv python -m src.track src.run_eval --model {모델} [--adapter ckpt/coco2017_s1_B_{tag}_{both|both_m2mean}/epoch1] --questions data/vhs/quant.jsonl --out results/vhs/raw/vhs_{e1_{tag}|s1_B_{tag}_{both|both_m2mean}}.csv`
- 문항은 14절과 같다: 1,379문항 (All 700, Any 679. N = 5·10·20), 사진 8,068장. 학습·val 사진이 든 문항을 뺀 기준은 분할 1의 문항 파일이라 세 모델에 똑같이 맞는다.
- 분석: `python -m src.bench_vhs report --tag {qwen3b|internvl8b}` (묶음 재추출 2,000회, 묶음 = 기준 물체와 대상 물체의 쌍). 학생 사이의 짝지은 차이는 같은 묶음 재추출로 낸다.
- 재현 관문: 같은 코드에 7B를 넣으면 14절의 값(min − 바닐라 +.026, mean − 바닐라 +.006, min − mean +.020)이 나와야 한다.

### 4-2. 사전 예측 (All 문항)

| 번호 | 예측 | 맞음의 기준 | 확신 | 예상 크기 |
|---|---|---|---|---|
| **P280** | 바닐라의 All 판별력은 사진이 많을수록 낮다 | 두 모델 모두 All AUROC(N=5) − All AUROC(N=20) ≥ .03 (점추정) | 중간 이상 (7B .838 → .744) | .04 ~ .15 |
| **P281** | min-target 학생이 바닐라보다 높다 | 두 모델 모두 All AUROC(N 합침)의 min − 바닐라 점추정 > 0이고, 1개 이상에서 짝지은 차이의 CI 하한 > 0 | 중간 | +.01 ~ +.05 |
| **P282** | min-target이 mean-target보다 높은 모델이 있다 | All AUROC(N 합침)의 min − mean CI 하한 > 0인 모델이 1개 이상 | 중간 이하 | InternVL3 +.00 ~ +.03, 3B −.01 ~ +.03 |

- 예측하지 않고 그대로 보고하는 것: Any 문항의 값, N별 학생 값, 임계값 0의 지표.
- 결과 사용 규칙: 세 모델을 한 표로 부록에 싣는다. "Visual Haystacks에서도"는 기준을 채운 모델 수로 쓴다. Visual Haystacks의 N에는 방해 사진 수가 섞여 있어 γ를 맞추지 않는다 (14절과 같다).

## 5. 서버와 실행 절차

- 사양: GPU 4장, 장당 32GB 이상 (48GB 권장). Gemma 4의 기존 최대 VRAM이 27.0GB라 24GB 장에는 올릴 수 없다. 나머지는 24GB에 들어간다 (기존 최대 22.1GB). 디스크 150GB 이상 (모델 4개 약 75GB, 환경 약 10GB, 사진 약 5GB, 가중치 4개 약 0.6GB).
- 받을 것: 모델 4개 (3B, InternVL3, Qwen3-VL, Gemma 4. 7B는 받지 않는다), COCO 사진 (분할 1의 test와 val 개발 표본, Visual Haystacks 8,068장), Open Images 사진 5,340장 (`scripts/fetch_openimages.py`, `download_manifest.csv`의 sha256과 전수 대조), 가중치 4개 (3B·InternVL3의 `both`·`both_m2mean` 분할 1).
- 품질 점검 (본 실행 전 관문. 넘는 대상은 쓰지 않고 원인을 본다)
  - 바닐라 4개: COCO test 분할 1 앞 24문항의 점수를 기존 결과와 비교한다. 차이의 최댓값 < 0.05.
  - 가중치 4개: 같은 24문항을 기존 학생 결과 (`results/coco2017_custom/raw/b/coco2017_s1_B_e1_test_{tag}_{both|both_m2mean}.csv`)와 비교한다. 같은 기준.
  - InternVL3 바닐라: Open Images seed 1 주 문형 앞 24문항을 기존 결과와 비교한다. 같은 기준.
  - 평가할 모든 문항 파일의 사진이 서버에 있는지 전수 확인한다 (없는 사진 0장).
- GPU 배정 (한 장에 한 프로세스)

| GPU | 순서 | 끝 (추정) |
|---|---|---|
| 0 | Gemma 4 CoT (개발 표본 → 상한 고르기 → 본 평가) | 약 3.0시간 |
| 1 | InternVL3 CoT → InternVL3 Open Images min-target 3회 → InternVL3 Visual Haystacks 3회 | 약 2.6시간 |
| 2 | Qwen3-VL CoT → InternVL3 Open Images mean-target 3회 → 3B Visual Haystacks 3회 | 약 2.9시간 |
| 3 | 3B Open Images: 바닐라 3회 → 문장 이해 점검 3회 → 학생 6회 | 약 2.4시간 |

- 벽시계: 준비 약 1시간 + 품질 점검 약 15분 + 실행 약 3시간. 합계 약 11 GPU-시간.
- 시간의 근거: `results/{cot_long,cot,openimages,vhs}/compute/runs.csv`. 7B의 자유 형식 CoT는 1.53 GPU-시간이었다. Gemma 4와 Qwen3-VL의 생성 시간은 기록이 없어 추정이다.
- 서버 쪽 스크립트 하나가 품질 점검부터 끝까지 이어서 돈다 (`setsid nohup`). 스레드 수를 8로 제한한다. 스크립트는 `logs/run/ext0102/`에 두고 서버에 직접 올린다.
- 실행 기록: `results/cot_long/run_ext0102.json` (`src.run_manifest`, 예측 커밋 해시 포함), `pip_freeze_ext0102.txt`, 시간은 각 `compute/runs.csv`.

## 6. 코드 변경 (사용자 승인 2027-01-02 "코드 바꾸고 커밋 push 해")

- `src/cot_long.py`: 입력을 만드는 곳에 Idefics3·Gemma 4 분기를 더한다 (사진 목록을 한 겹 더 감싼다. 그 모델의 직접 답 평가 `ExtVLM.build_inputs`와 같은 호출). 기존 모델의 경로와 `src/cot_eval.py`는 바꾸지 않는다. `tests/test_cot_long.py`에 확인을 더한다.
- 새 파일 `scripts/ext_cot_oi_vhs.py`: 분석과 판정 (`cot`, `oi`, `vhs`)과 재현 관문 (`gate`). 기존 스크립트(`cot_long_analysis.py`, `cot_long_text_check.py`, `openimages_analysis.py`, `polarity_analysis.py`, `src/bench_common.py`)의 함수를 부른다. 출력은 `results/ext0102/analysis/`.
  - 이 커밋 시점에는 `gate`만 돌렸다 (7B의 기존 결과만 읽는다). 모두 통과했다: 자유 형식 CoT의 정확도 하락 +.190·AUROC 하락 +.166·기준선과의 차이 −.306·Z − D +.029·글 판별 값, Open Images의 학생 차이 네 개와 AUROC·γ, Visual Haystacks의 차이 세 개와 N=5 → N=20 하락.
- 새 파일 `logs/run/ext0102/{prep.sh, run.sh}`: 서버 준비와 실행 (git 추적 대상이 아니다).
- 이 문서는 `git add -f`로 추적한다. `docs/PREREGISTRATION.md`에 P269–P282와 실행 전 커밋 해시를 적는다.

## 7. 승인

- 코드 변경, 사전 예측 문서와 코드의 커밋, 원격 push: 승인받음 (2027-01-02).
- GPU 서버: 사용자가 2027-01-02 18:40쯤 넘겨줌 (RTX 4090 49GB 4장, 디스크 150GB).
- 끝난 뒤 서버를 지우는 일은 따로 승인받는다.
