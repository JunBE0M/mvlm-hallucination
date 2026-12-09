# 학생의 일반 능력 보존: POPE (설계, 2026-12-09)

- 상태: **설계와 사전 예측.** 2026-12-09 사용자가 문서 검토를 위임했다("알아서 다 하라"). 그래서 이 문서는 사용자의 별도 확인 없이 커밋하고, push 뒤에 실행한다. 기존 코드·결과 파일은 건드리지 않는다.
- 목적: LoRA 학생이 단일 사진의 객체 존재 판단(단일 이미지 환각)과 Yes/No 판단 일반을 망가뜨리지 않는지 확인한다. 학습 없음, 평가만.
- 예측 번호: P170–P179 (`PREREGISTRATION.md` 2절의 2026-12-09 번호 배분).

## 1. 벤치마크와 사진 겹침
- **POPE** (COCO, random / popular / adversarial). 각 3,000문항(Yes 1,500 / No 1,500), 사진 500장(COCO val2014)을 세 분할이 같이 쓴다. 합 9,000문항.
- 출처: HF `lmms-lab/POPE` (config `default`, `data/test-0000{0,1,2}-of-00003.parquet`). 문항·정답·사진 bytes가 들어 있다. 공식 저장소(AoiDragon/POPE)의 `coco_pope_{random,popular,adversarial}.json`과 같은 문항으로 알려져 있으나 직접 대조하지 않았다 → 구현 때 문항 수와 Yes/No 균형(위 숫자)만 확인했고, 공식 파일과의 문장 대조는 결과 절에 적는다.
- **겹침 검사 (COCO 이미지 id 기준, 2026-12-09 확인):** val2014 사진 일부는 COCO 2017에서 train2017로 들어갔다.

| 우리 분할 | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| train과 겹치는 POPE 사진 | 22 | 21 | 17 |
| val과 겹침 | 8 | 13 | 6 |
| test와 겹침 (학습에 안 쓰임) | 50 | 56 | 55 |

  - seed 1–3 train의 합집합과 겹치는 사진은 **56장, 문항 1,008개**다.
  - **주 결과: 이 1,008문항을 뺀 7,992문항** (모든 모델에 같은 부분집합). 전체 9,000문항 결과는 보조로 같이 보고한다.
  - dHash 기반 중복 검사(다른 id의 같은 사진)는 하지 않는다. COCO 안에서 같은 사진이 다른 id로 들어간 경우는 드물다고 보고, 한계로 적는다.

## 2. 대상
| 백본 | 모델 | seed |
|---|---|---|
| Qwen2.5-VL-7B | 바닐라, b (M2-Min), M2-Mean, M1-Min, GT, CE SFT, 단일 SFT 2종 (cnt, exp) | 1 |
| Qwen2.5-VL-3B | 바닐라, b | 1–3 |
| InternVL3-8B | 바닐라, b | 1–3 |

- 학생 체크포인트는 2026-12-09에 원래 명령 그대로 재학습한 것이다 (기존 `ckpt/` 분실). 재학습한 학생의 test 점수가 기존 csv와 같은지(재현 점검)는 `raw/retrain/`에 따로 기록하고, 결과 절에 적는다. 재현이 어긋나면(∀ AUC 차이 > .005) POPE 결과는 "재학습한 학생"의 것으로 표시한다.

## 3. 실행
- 질문 문장: POPE 원문 뒤에 우리 단일 사진 질문과 같은 꼬리 `" Please answer with Yes or No."`를 붙인다 (예: `"Is there a snowboard in the image? Please answer with Yes or No."`). 점수 m = logit("Yes") − logit("No"), 첫 답 토큰 (`run_eval` 그대로).
- 해상도: 기존과 같은 `max_pixels` 200,704.
- 사진은 parquet의 bytes를 그대로 jpg로 쓴다 (`bench/pope/val2014/`, gitignore). 문항 파일 `data/pope/pope.jsonl` (N=1, `qtype` = `pope_{분할}`, `in_train_any` 표시).

## 4. 지표
- 분할별(random / popular / adversarial)과 세 분할 평균.
- **F1** (Yes를 양성으로), 정확도, **Yes 비율**, 임계값 0. 판별력은 **AUC** (m 점수).
- 차이의 신뢰구간: **사진 단위 재추출 2,000회** (POPE에는 pair_id가 없고, 같은 사진의 문항 6개가 묶여 있으므로 사진을 단위로 뽑는다). 학생 − 바닐라는 같은 재추출 안에서 계산한다.
- 7B 학생의 대표 판정은 세 분할 평균 F1로 한다.

## 5. 사전 예측 (실행 전 기록 2026-12-09 21:07 한국시간 — 처음 커밋 b3977e0 에 적은 "21:30"은 잘못 적은 시각이라 커밋 시각으로 정정했다. 예측 내용은 바꾸지 않았다. 학생들의 POPE 결과와 단일 사진 점수는 보지 않았다)
- **P170 (보존, 주 예측)**: 다중 사진 학생(7B의 b, M2-Mean, M1-Min, GT, CE; 3B·InternVL3의 b 각 seed) 각각에서 POPE 세 분할 평균 F1의 학생 − 바닐라 차이가 **±2점 안**이다 (점추정, 학생별 판정. 7B 5개 + 3B 3개 + InternVL3 3개 = 11개 중 몇 개인지 보고).
- **P171 (판별력 보존)**: 위 11개 학생 모두 POPE 평균 AUC가 바닐라보다 .01 넘게 낮지 않다.
- **P172 (단일 SFT의 Yes 쏠림)**: 단일 SFT 2종(cnt, exp)은 바닐라보다 POPE Yes 비율이 높다 (차이의 사진 단위 CI 하한 > 0).
- **P173 (확신 낮음)**: b(M2-Min)는 바닐라보다 Yes 비율이 낮거나 같다 (점추정). min 목표는 "하나라도 없으면 No"를 가르치므로, 단일 사진에서도 No 쪽으로 약간 밀 수 있다.
- **P174 (adversarial이 가장 어렵다)**: 바닐라 세 모델 모두 F1이 random > popular > adversarial 순이다 (POPE 원 논문의 일반적 순서).

## 6. 결과에 따른 논문 문장
| 결과 | 논문 문장 (초안) |
|---|---|
| P170·P171 맞음 (11개 중 10개 이상) | "The LoRA students preserve single-image object recognition: on POPE (excluding images seen in training), F1 changes by at most … points and AUC by at most …." (부록 표, 본문 한 줄) |
| 일부 학생만 ±2 밖 | 그 학생과 방향(Yes 쏠림 / No 쏠림)을 적고, 임계값 문제인지(AUC는 유지, F1만 변함) 판별력 문제인지(AUC도 떨어짐) 나눠 쓴다. `threshold_report`(3번 실험)의 "AUC는 오르지만 임계값은 옮겨지지 않는다"와 연결 |
| AUC가 .01 넘게 떨어지는 학생이 있음 | 한계 절에 "다중 사진 집계를 가르치면 단일 사진 판별력이 …만큼 떨어진다"를 숫자로 적는다 |
| P172 맞음 | "Training on single-image labels alone shifts the model toward Yes (+… pp on POPE) without fixing multi-image aggregation", 단일 SFT 대조군 절에 추가 |

## 7. 선택: 다중 이미지 일반 벤치 (조사만, 실행은 따로 정함)
| 후보 | 규모 | 형식 | 사진 확보 | 우리 코드로 채점 | 7B 1개 모델 예상 |
|---|---|---|---|---|---|
| Mantis-Eval | 217문항 | 객관식·짧은 답 | HF `TIGER-Lab/Mantis-Eval` | 객관식 글자 토큰 logit 비교 (새 코드 약 80줄) | 수 분 |
| MuirBench | 2,600문항, 사진 11,264장 | 객관식 | HF `MUIRBENCH/MuirBench` | 같음 | 약 30–40분 |
| BLINK | 3,807문항 (일부만 다중 사진) | 객관식 | HF `BLINK-Benchmark/BLINK` | 같음 | 약 30분 |

- 판단: 하려면 **MuirBench**가 가장 맞다 (다중 사진 전용, 규모가 신뢰구간을 내기에 충분). 7B 바닐라 + 학생 7개 ≈ 4–5 GPU시간. 실행 여부는 이번 GPU 세션이 끝난 뒤 남은 시간으로 정하고, 하게 되면 이 절에 날짜와 함께 "실행 전 추가"로 예측을 적은 뒤 돌린다.

## 8. 구현과 비용
- 새 파일 `scripts/make_pope.py`: parquet → `bench/pope/val2014/*.jpg`, `data/pope/pope.jsonl` (+ 겹침 표시). 기존 `src.run_eval`을 그대로 쓴다 (`--adapter`로 학생).
- 새 파일 `scripts/pope_analysis.py`: 4절 지표, 사진 단위 재추출.
- CPU 테스트: 변환 결과의 문항 수(9,000), 분할별 Yes/No 균형(1,500/1,500), 겹침 문항 수(1,008), 질문 꼬리.
- 비용 (기존 실측: 7B 단일 사진 약 0.23초/장, 3B 약 0.11, InternVL3 약 0.08)

| 백본 | 모델 수 | 문항 | GPU시간 |
|---|---|---|---|
| 7B | 8 | 9,000 | 약 4.6 |
| 3B | 4 | 9,000 | 약 1.1 |
| InternVL3 | 4 | 9,000 | 약 0.8 |
| **합** | 16 | 144,000 forward | **약 6.5** (VRAM 7B 약 18GB, 48GB 한 장) |
