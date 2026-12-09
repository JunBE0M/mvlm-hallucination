# 상용 모델 행동 점검: Claude Sonnet 5.5 (설계, 2026-12-09)

- 상태: **보류 (2026-12-09 사용자 결정, 비용 문제로 지금은 실행하지 않음).** 설계와 사전 예측은 결과를 보기 전에 적은 그대로 둔다. 다시 하게 되면 이 줄에 날짜와 함께 적고, 모델이나 범위를 바꾸면 "실행 전 변경"으로 따로 기록한다. 기존 코드·결과 파일은 건드리지 않는다.
- 목적: 리뷰어 질문 "공개 모델만의 문제 아닌가? 상용 모델은 잘하지 않나?"에 답한다. 메커니즘 분석(γ, β, attention)이 아니라 **현상의 일반성**만 본다.
- 범위: 상용 모델 1개, 학습 없음. 점수(logit)를 받을 수 없으므로 생성된 답만 쓴다.
- 예측 번호: P180–P189 (`large_model.md` 앞머리의 번호 배분 참고).

## 1. 모델과 조건
- 모델: **Claude Sonnet 5.5** (`claude-sonnet-5-5`). 고른 이유: 생각(thinking)을 끄고 켤 수 있어 아래 두 조건을 같은 모델에서 비교할 수 있다. Opus 5.5는 생각을 끌 수 없어 조건 A를 만들 수 없다.
- API는 logprobs를 주지 않는다. 그래서 AUC·γ·β는 내지 않고, 정답률과 Yes 비율만 낸다.

| 조건 | 설정 | 대응하는 공개 모델 조건 |
|---|---|---|
| **A. 바로 답하기** | `thinking: {type: "between_tools"}` (생각 끔), 출력 상한 16토큰 | 바닐라 e1 (첫 답 토큰) |
| **B. 생각 켜기** | `thinking: {type: "adaptive"}`, `effort: "high"`, 출력 상한 16,000토큰 | 단계별 추론 조건 (`cot_prompt_control.md`) |

- 질문 문장은 기존과 똑같다 (`"Is there a {obj} in all {N} images? Please answer with Yes or No."` 등, 문항 jsonl의 `question`). 사진은 문항의 순서대로 질문 앞에 둔다. 시스템 프롬프트 없음.
- 사진 해상도: 공개 모델과 같은 정보량이 되도록 사진 면적을 200,704픽셀(기존 `max_pixels`) 이하로 비율을 유지해 줄여 보낸다 (JPEG, 품질 95). 원본이 그보다 작으면 그대로.
- 답 읽기: 응답 텍스트에서 처음 나오는 단어 "yes" 또는 "no"(대소문자 무시)를 답으로 한다. 둘 다 없거나 거절(`stop_reason: refusal`)이면 "판독 불가"로 세고 따로 보고한다. 판독 불가는 오답으로 셈한 값과 뺀 값을 둘 다 낸다.
- 재현성: 모델 id, 요청 본문의 해시, 응답 원문(JSON)을 문항별로 저장한다. 같은 문항을 다시 보내지 않는다 (판독 불가도 재시도하지 않는다. 네트워크 오류만 재시도).

## 2. 문항
| 세트 | N | 문항 수 |
|---|---|---|
| test seed 1 | 2·4·6·8 | ∀ 800 (Yes 400 / No 400), ∃ 800 |
| test_extN seed 1 | 10·12·14 | ∀ 600, ∃ 600 |
| **합 (조건당)** | | **2,800** |

- 두 조건 × 2,800 = 5,600 요청. Message Batches API(50% 할인)로 보낸다.

## 3. 지표 (실행 전에 고정)
- **반례 검출률**: ∀ 정답 No 문항(`forall_no`, 사진 한 장에만 객체가 없음)의 정답률. 공개 모델에서 무너진 것이 이 값이다. 주 지표.
- ∀ 균형 정확도: (forall_yes 정답률 + forall_no 정답률) / 2.
- ∃ 균형 정확도 (대조: ∃는 공개 모델에서 무너지지 않았다).
- 최소 쌍 정답률: 같은 `pair_id`의 forall_yes와 forall_no를 둘 다 맞힌 비율.
- Yes 비율 (∀ 전체).
- 신뢰구간: 쌍(`pair_id`) 재추출 2,000회. N 사이의 차이는 같은 재추출 안에서 계산한다.
- 공개 모델의 같은 지표 (임계값 0의 답)를 같은 표에 둔다 (기존 csv에서 다시 계산).

## 4. 경쟁 가설과 판정 기준
| 가설 | 조건 A의 반례 검출률 | 조건 B의 반례 검출률 |
|---|---|---|
| H-fail: 상용 모델도 무너진다 | N=2 → 8에서 10%p 이상 하락 (CI 하한 > 0) | 하락 (5%p 이상) |
| H-reason: 바로 답하면 무너지고 생각하면 버틴다 | 10%p 이상 하락 | 하락 < 5%p, N=8에서 A보다 10%p 이상 높음 |
| H-robust: 둘 다 버틴다 | 하락 < 5%p, N=8에서 ≥ 90% | 하락 < 5%p |
| 판정 불가 | 판독 불가 > 5% 또는 ∃ 균형 정확도 < 90% (과제 자체를 못 함) | |

- N=10·12·14는 무너지기 시작하는 지점을 찾는 보조 결과다. 가설 판정은 N=2와 N=8로 한다 (공개 모델과 같은 범위).

## 5. 사전 예측 (실행 전 기록 2026-12-09 20:50 한국시간. Claude의 이 과제 결과는 아무것도 보지 않았다)
- **P180 (바로 답하기의 현상, 주 예측, 확신 중간)**: 조건 A의 반례 검출률이 N=8에서 N=2보다 10%p 이상 낮다 (차이의 CI 하한 > 0).
- **P181 (∃는 유지)**: 두 조건 모두 ∃ 균형 정확도가 모든 N(2–14)에서 90% 이상이다.
- **P182 (오류 방향)**: 조건 A에서 ∀의 오류는 거짓 Yes(반례를 놓침)가 거짓 No보다 많다.
- **P183 (생각의 효과)**: 조건 B의 반례 검출률이 N=8에서 조건 A보다 10%p 이상 높다.
- **P184 (생각해도 남음, 확신 낮음)**: 조건 B의 반례 검출률도 N=2 → 14에서 5%p 이상 떨어진다.
- **P185 (판독 가능)**: 두 조건 모두 판독 불가가 2% 이하다.

## 6. 결과에 따른 논문 문장
| 결과 | 논문 문장 (초안) | 위치 |
|---|---|---|
| H-fail | "The phenomenon is not limited to open models: a commercial model (Claude Sonnet 5.5) misses the single counterexample in …% of all-questions at N = 8, versus …% at N = 2, even with extended thinking." | 본문 한 줄 + 부록 표 |
| H-reason | "Answering directly, a commercial model shows the same collapse (…% → …%); with extended thinking it largely recovers. This matches our diagnosis: the failure is in aggregating per-image evidence, and explicitly judging each image (as reasoning traces do) restores the min-like decision." | 본문 (진단을 지지하는 근거) |
| H-robust | "A commercial model with undisclosed scale and training does not show the collapse at N ≤ 14; our claims concern open VLMs, where we can measure and intervene on the aggregation." 범위를 초록·한계 절에 명시 | 한계 절 |
| 판정 불가 | 숫자와 이유만 부록에 적는다 | 부록 |

- 공개 모델의 단계별 추론 결과(생각을 시켜도 4장 이상에서 회복하지 못함, P24·P25 틀림)와 H-reason이 어긋나는 점은 결과 절에서 따로 논의한다 (모델 능력 차이).

## 7. 구현과 비용
- 새 파일 `src/api_eval.py`: 문항 jsonl → Batch 요청 만들기(사진 리사이즈, base64), 제출, 결과 회수(`custom_id` = qid + 조건), 답 읽기, csv 저장 (기존 e1 csv와 같은 열 일부 + `answer_text`, `parsed`, `stop_reason`, 토큰 사용량). 공식 `anthropic` SDK (2.18.0) 사용.
- 새 파일 `scripts/commercial_analysis.py`: 3절 지표, 공개 모델과의 표.
- CPU 테스트: 요청 본문 생성(사진 순서, 리사이즈 상한), 답 읽기 규칙(대소문자, "No." "Yes," 등, 둘 다 없음), 가짜 응답으로 csv 생성.
- 실행 전 점검: 조건마다 단일 사진 질문 5개만 동기 호출로 보내 형식(응답이 Yes/No로 시작하는지)을 확인한다. 이 5문항은 본 실험 문항과 겹치지 않게 val에서 고르고, 정답률은 보지 않고 형식만 본다.

비용 (추정, Sonnet 5.5 입력 $2 / 출력 $10 per 1M 토큰, Batch 50% 할인 전)

| 항목 | 입력 토큰 | 출력 토큰 | 비용 |
|---|---|---|---|
| 조건 A (2,800 요청, 사진당 약 270토큰) | 약 6.2M | 약 0.02M | 약 $12.6 |
| 조건 B (2,800 요청) | 약 6.2M | 약 0.8–2.8M (생각 포함) | 약 $20–41 |
| **합** | | | **약 $33–54 → Batch 할인 후 약 $17–27** |

- 사진 토큰 수와 생각 토큰 수는 추정이다. 점검 5문항의 실제 사용량으로 다시 계산해 이 문서에 적는다.
- 인증: 서버에서 사용자가 `ant auth login`으로 로그인하거나 `/workspace/.env`에 `ANTHROPIC_API_KEY`를 둔다. 키를 코드·로그·문서에 남기지 않는다.
