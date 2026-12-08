# 일반 다중 이미지 능력 점검: MuirBench (설계와 사전 예측 P135–P137)

- 상태: **확정 (2026-12-08 22:10 한국시간, 사용자 승인). 실행 전.** 실행 전에 이 문서를 커밋하고 해시를 `PREREGISTRATION.md`에 적는다.
- 작성 당시 저장소 HEAD: `6796fe4` (2026-12-05 19:07). 결과를 보기 전에 쓴다.
- 실행 준비 (2026-12-08 22:25 한국시간, 사용자 지시 "muir벤치 실행 준비 진행해줘"). 예측과 판정 기준은 바꾸지 않았다.
  - 데이터 고정: revision `4c393cffc985c77d28de3b9045e2e5186920df80` (HF 최신과 같음, 라이선스 CC-BY-4.0). 로컬 변환 결과 문항 2,600, 이미지 11,264, 답할 수 있는 문항 1,300, 이미지 앞 배치(fallback) 0, 점검 문제 0. 문항 파일 `data/muirbench/muirbench.jsonl` sha256 `b3882ff8d7d465bc48d4b1c9b87708b7767082ee54705a5ed7936fcc04a002ce`. 서버에서 같은 revision으로 다시 변환해 해시가 같은지 확인한다.
  - 실행 전에 본 모델 출력 (파이프라인 확인용, 판정에 쓰지 않음): Qwen2.5-VL-3B Vanilla 앞 6문항 (로컬 Mac, MPS, 과제 Geographic Understanding 한 가지). 오류 0, 생성 답·추출값·첫 토큰·보기 logit 예측이 6문항 모두 일치. 학생 조건의 출력은 보지 않았다.
  - 실제 프로세서 확인: Qwen2.5-VL-7B와 InternVL3-8B-hf에서 보기 글자 바로 뒤에 해당 이미지가 들어가고(예: "A. <이미지>"), InternVL3는 이미지당 448 타일 1장(토큰 256개), 보기 글자 A–E는 각각 한 토큰(id 32–36).
  - 어댑터 점검용 COCO val2017 사진: 어댑터 9개가 같은 10문항(사진 14장)을 쓴다. 로컬에는 COCO 사진이 없어 점검은 서버에서 한다.
  - 서버 명령: `logs/jobs_muir.txt`.
- 2026-12-08 결정
  - 12-05의 "새 GPU 실험 없음"에서 이 점검 하나만 예외로 연다. 새 연구 질문은 열지 않는다. 이 점검 뒤에는 논문 작성에 집중한다.
  - MuirBench·MMIU에는 N을 바꿀 수 있는 All형 문항이 없어 희석 검증에는 쓰지 않는다 ("each image" 문항은 MuirBench 28개, MMIU 18개(NLVR2), 모두 이미지 2장). BLINK·MMIU는 하지 않는다.
  - 규모: 학습 seed 1, 12개 조건 (7B 6개 + 3B·InternVL3 각 3개). 주 지표는 생성 답의 정답률 (lmms-eval과 같은 방식).
- 논문 위치: 부록 "General multi-image capability check"(결과를 보기 전이라 "retention"이라고 쓰지 않는다), 본문은 한두 문장.

## 1. 목적
- 집계 감독 학습이 **일반 다중 이미지 객관식 과제의 정답률과 답 형식을 바꾸는지** 확인한다. 리뷰어 질문 "특정 양화 질의를 고치는 대신 일반 능력을 해치지 않는가"에 대한 답이다.
- 떨어지면 그대로 보고하고 학습의 비용(trade-off)으로 쓴다. 일반 능력이 좋아졌다는 말은 결과와 상관없이 쓰지 않는다.

## 2. 평가 대상 (학습 seed 1, 12개 조건)
| 조건 | Qwen2.5-VL-3B | Qwen2.5-VL-7B | InternVL3-8B |
|---|---|---|---|
| Vanilla | O | O | O |
| CE SFT | — | `coco2017_s1_B_qwen7b_ce` | — |
| M1-Mean | — | `coco2017_s1_B_qwen7b_both_m1mean` | — |
| M1-Min | — | `coco2017_s1_B_qwen7b_both_m1min` | — |
| M2-Mean | `coco2017_s1_B_qwen3b_both_m2mean` | `coco2017_s1_B_qwen7b_both_m2mean` | `coco2017_s1_B_internvl8b_both_m2mean` |
| M2-Min (= b) | `coco2017_s1_B_qwen3b_both` | `coco2017_s1_B_qwen7b_both` | `coco2017_s1_B_internvl8b_both` |

- 어댑터 경로는 `ckpt/<이름>/epoch1`, 9개 모두 로컬에 있음 (2026-12-08 확인).
- LoRA r 16, α 32, 언어 모델 층의 q·k·v·o·gate·up·down. 학습 손실은 Yes/No 답 토큰에만 걸려 있다. 객관식 보기 글자(A–E)는 학습에서 다루지 않았다.
- 학습 목표: CE SFT는 정답 Yes/No 교차 엔트로피, M1은 단일 이미지 질문 점수, M2는 격리 판독 점수. All 질의의 목표만 Mean / Min으로 다르다.

## 3. MuirBench와 평가 프로토콜
| 항목 | 내용 |
|---|---|
| 출처 | HF `MUIRBENCH/MUIRBENCH`, 설정 `default`, 분할 `test` (마지막 커밋 2024-07-01). 내려받을 때 revision 해시와 parquet sha256을 manifest에 적는다 |
| 문항 | 2,600개, 과제 12개. 이미지 2–9장 (평균 4.33). parquet 약 429 MB |
| 이미지 위치 | `question`과 `options` 안의 `<image>` 자리. 2,600문항 모두 자리 수 = 이미지 수. 1,442문항은 보기 자체가 이미지 |
| 답할 수 없는 짝 | 1,300쌍 (`counterpart_idx`, 대칭). 모든 쌍이 같은 과제이고, 쌍마다 정확히 하나가 "None of the choices provided"가 정답 (2026-12-08 직접 확인) |
| 보기 글자 | 최대 E (보기 3개 308, 4개 1,256, 5개 1,036문항) |
| 공개 점수 (7B) | 59.6 (Qwen2.5-VL 기술 보고서 arXiv 2502.13923v1 Table 3, 평가 도구·해상도는 적혀 있지 않음) |

**프롬프트와 입력** (lmms-eval `lmms_eval/tasks/muirbench/utils.py`, 커밋 `757f01500c77fd9043611bcea6ad8b012579426b` (2026-11-27)를 그대로 옮긴다)
- 텍스트: `{question}\nA. {o1}\nB. {o2}…\nAnswer with the option's letter from the given choices directly.`
- 텍스트를 `<image>`로 나누고, 조각 사이에 이미지를 순서대로 넣는다 (빈 조각은 넣지 않음). 자리 수와 이미지 수가 다르면 이미지를 먼저 두는 대체 규칙(2,600문항 중 해당 없음).
- 사용자 차례 하나, 시스템 프롬프트는 chat template 기본값.

**생성** (lmms-eval `muirbench.yaml`과 Qwen2.5-VL 래퍼와 같게)
- greedy (`do_sample=False`, `temperature=None`, `top_p=None`, `num_beams=1`), `max_new_tokens=16`, `eos_token_id`는 tokenizer의 eos, `use_cache=True`. 그 밖의 생성 설정은 모델의 `generation_config` 기본값을 그대로 둔다 (lmms-eval도 덮어쓰지 않음. Qwen2.5-VL은 repetition_penalty 1.05). 실제 적용된 값을 run.json에 적는다.
- 디코드: 새로 생성된 토큰만, `skip_special_tokens=True`.

**답 추출과 채점** (lmms-eval과 같음)
- 추출: 응답이 정규식 `^\s*([A-Z])\.`에 맞으면 그 글자, 아니면 응답 문자열 그대로.
- 정답: 추출값과 정답 글자를 각각 소문자로 바꾸고 앞뒤 공백을 뺀 뒤 같으면 정답.

**해상도 (주 설정)**: 학습 때와 같게 한다. Qwen2.5-VL은 `longest_edge` 200,704 픽셀 (이미지당 최대 256 토큰), InternVL3는 이미지당 448px 타일 1개 (`crop_to_patches=False`). 학생을 학습 분포 안에서 평가하고 바닐라도 같은 설정으로 잰다. 바닐라는 공개 점수보다 낮을 수 있으며, 표 캡션에 설정을 적는다.

## 4. 지표
| 지표 | 정의 | 역할 |
|---|---|---|
| **생성 정답률** | 3절의 추출·채점, 2,600문항 전체 | **주 지표** (P135·P136) |
| **유효 답 비율** | 추출값(앞뒤 공백 제거)이 그 문항의 보기 글자 가운데 하나 (대소문자 무시) | 형식 준수 (P137) |
| 보기 logit 정답률 | 답 위치 첫 토큰 logit (lm_head fp32) 가운데 그 문항 보기 글자의 최댓값 | 보조. 생성 답이 형식을 벗어나도 보기 안에서는 고를 수 있는지 |
| 첫 토큰 유효율 | 첫 토큰 전체 어휘의 최상위가 그 문항의 보기 글자 토큰 | 보조 |
| 과제별 정답률 | 12개 과제 | 기술 통계 |
| 답할 수 있는 / 없는 문항별 정답률 | 1,300 / 1,300 | 기술 통계 |

- 첫 토큰 logit은 생성의 첫 forward(prefill)에서 마지막 위치의 은닉 상태를 받아 fp32 lm_head로 계산한다. forward를 따로 한 번 더 하지 않는다. 글자 토큰은 공백 없는 대문자 한 토큰이어야 하며, 로드 시 확인해 아니면 멈춘다.
- 문항마다 저장: idx, task, 답할 수 있는지, 이미지 수, 입력 토큰 수, 생성 문자열, 추출값, 정오, 유효 여부, 보기 글자별 logit, 보기 logit 예측과 정오, 첫 토큰 id·문자열과 유효 여부, 생성 토큰 수.

## 5. 분석
- 같은 백본 안에서는 모든 조건이 같은 문항, 같은 입력이다. 짝지어 비교한다.
- 재추출: **답할 수 있는/없는 짝 1,300개를 단위로**, 과제 안에서 2,000회 재추출한다. 모든 조건에 같은 재추출을 쓴다. 95% 백분위 구간.
- 비교
  - Min − Mean: 4개 (7B M1, 7B M2, 3B M2, InternVL3 M2)
  - Min − Vanilla: 4개 (7B M1-Min, 7B M2-Min, 3B M2-Min, InternVL3 M2-Min)
  - 그 밖의 학생 − Vanilla (CE SFT, M1-Mean, M2-Mean): 기술 통계와 구간만, 예측 없음
- 구간은 문항 변동만 담는다. 학습 seed 하나라 학습 사이 변동은 모른다 (한계로 적는다).
- 과제별, 답할 수 있는지별 차이는 사후 탐색으로 표시하고 주장에 쓰지 않는다.

## 6. 사전 예측 (P135–P137)
단위는 생성 정답률 또는 유효 답 비율의 %p. 판정은 점추정으로 한다. 구간은 함께 적는다.

| 예측 | 내용 | 기준 | 칸 |
|---|---|---|---|
| **P135** | Min 목표 학생의 일반 능력이 Mean 목표 학생보다 크게 떨어지지 않는다 | Min − Mean ≥ −2.0%p (생성 정답률) | 4칸 모두 |
| **P136** | Min 목표 학습 뒤에도 바닐라의 일반 능력이 대부분 남는다 | Min − Vanilla ≥ −3.0%p (생성 정답률) | 4칸 모두 |
| **P137** | Min 목표 학습 뒤에도 답 형식을 지킨다 | Min 학생 유효 답 비율 − Vanilla 유효 답 비율 ≥ −5.0%p | 4칸 모두 |

- 확신: P135 중간 이상, P136 중간, P137 중간.
- 방향 예측(어느 쪽이 높은지)은 하지 않는다.
- 논문 문장의 강도: 칸의 95% 구간 하한까지 기준을 넘으면 "크게 떨어지지 않았다"고 쓸 수 있다. 점추정만 넘으면 숫자와 구간만 적고 그런 문장은 쓰지 않는다.

## 7. 품질 점검과 중단 기준 (결과를 보기 전에 정함)
- **어댑터 점검**: 어댑터마다 LoRA 모듈 수를 기록하고, COCO test 문항 10개로 기존 결과 파일의 m과 같은지 본다 (차이 0.05 이내). 다르면 그 조건을 멈춘다. 필요한 COCO 사진은 서버에 함께 올린다.
- **파이프라인 점검 (오류 찾기용, 판정 아님)**: 7B Vanilla를 lmms-eval 기본 해상도(min_pixels 200,704, max_pixels 1,605,632)로 한 번 더 돌린다. 공개 점수 59.6과 4.0%p 넘게 다르면 학생 분석 전에 프롬프트, 이미지 배치, 추출 규칙을 점검한다.
- **메모리 초과**: 문항을 빼고 정답률을 계산하지 않는다. 초과가 나면 같은 설정으로 더 큰 메모리의 GPU에서 그 문항을 다시 돌린다 (해상도·프롬프트는 바꾸지 않는다). 그래도 안 되면 그 조건을 멈추고 문항과 원인을 보고한다. 조건마다 평가 문항이 같아야 한다. 주 설정은 문항당 이미지 토큰이 최대 약 2.3k라 초과 가능성은 낮다.

## 8. 결과에 따른 논문 서술 (결과를 보기 전에 정함)
- P135·P136·P137이 맞고 구간 하한까지 기준을 넘으면: 부록 표 + 본문 한 문장. 예: "On MuirBench, min-target students changed accuracy by at most X points relative to the vanilla model and by at most Y points relative to mean-target students (Appendix Z)." "일반 능력이 보존되었다"처럼 넓게 쓰지 않는다.
- P135가 틀리면: min 목표 자체가 일반 과제에 영향을 준다. 방향과 크기를 숫자로 쓰고 한계 절에 넣는다.
- P136이 틀리면: 학습의 비용으로 한계 절에 쓴다. Mean 학생과 CE SFT도 함께 떨어지면 집계 목표가 아니라 좁은 과제 LoRA 학습 자체의 영향으로 쓴다.
- P137이 틀리면: 답 형식이 흔들렸다고 쓰고, 생성 정답률과 보기 logit 정답률을 함께 보고한다.
- 해상도가 공식 설정과 다르다는 점, 학습 seed 하나라는 점을 캡션에 쓴다.

## 9. 실행 규모와 GPU 시간 (어림값)
- 주 설정: 12개 조건 × 2,600문항 = 31,200회 생성. 문항당 입력 약 1.2k 토큰, 답은 보통 2토큰(글자 + 끝). RTX 4090 한 장에서 조건당 약 10–15분, 12개 약 2–3시간.
- 파이프라인 점검 1회: 약 20–30분.
- 어댑터 점검: 조건당 1분 미만.
- 순서: 어댑터 점검 → 7B Vanilla 주 설정 → 파이프라인 점검 → 나머지 11개. 실제 시간은 7B Vanilla 한 번으로 다시 잰다.
- 데이터: parquet 약 429 MB, 서버에서 받는다.

## 10. 코드 구성 (2026-12-08 사용자 승인, 기존 파일은 고치지 않음)
| 파일 | 하는 일 |
|---|---|
| `src/bench_muir.py` | `convert`: HF parquet(고정 revision) → `bench/muirbench/images/`에 이미지 원본 바이트로 저장, `data/muirbench/muirbench.jsonl` + manifest. `run`: `load_model(name, adapter=…)`, 3절 입력으로 생성 + 첫 토큰 logit 저장 → `results/muirbench/raw/<tag>.csv` (이어 하기 가능). `adapter-check`: COCO 문항 10개로 기존 m과 비교. `report`: 지표, 짝 단위 재추출, P135–P137 판정 → `results/muirbench/analysis/` |
| `tests/test_bench_muir.py` | 텍스트 조립과 이미지 순서(lmms-eval과 같음), 추출·채점 규칙, 유효 답 판정, 짝 단위 재추출, 작은 랜덤 모델(`tests/tiny_qwen.py`)로 한 문항 실행 |
| `logs/jobs_muir.txt` | 서버 실행 명령 목록. 실행 기록은 `src.run_manifest`의 run.json |

- interleave 입력은 새 파일 안에서 `vlm.processor.apply_chat_template`(content 목록에 text·image를 순서대로)와 모델별 호출 인자로 만든다. `src/models.py`는 바꾸지 않는다.
- 파이프라인 점검의 해상도는 `load_model(..., max_pixels=1_605_632, min_pixels=200_704)`로 준다 (기존 인자).
