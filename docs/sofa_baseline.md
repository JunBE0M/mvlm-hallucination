# SoFA 기준선: 위치 편향을 고치면 희석도 사라지나 (설계, 2026-12-09)

- 상태: **설계, 구현, CPU 테스트까지.** 2026-12-09 사용자가 문서 검토를 위임했다. 예측을 커밋하고 push한 뒤 GPU에서 실행한다. 기존 코드·결과 파일은 건드리지 않는다.
- 목적: 리뷰어 질문 "반례 희석은 앞쪽 사진을 못 보는 위치 편향(Tian et al., CVPR 2025)이 아닌가?"에 직접 답한다. 위치 편향을 줄이는 학습 없는 방법(SoFA)을 우리 데이터에 적용해, 위치 편향은 줄어도 ∀ 희석은 남는지 본다.
- 예측 번호: P160–P169.

## 1. 원문에서 확인한 것 (arXiv 2503.13792v1 TeX 원본, 2025-03-18 제출)
| 항목 | 원문 | 위치 |
|---|---|---|
| 공식 | H_soft = Softmax(QKᵀ/√d) ⊙ M_soft V, M_soft = (1−σ)·1_causal + σ·1_bidirectional. "linear interpolation between inter-image causal attention and its bidirectional counterpart" | `sec/4_method.tex` 42–48행 (식 2) |
| 바꾸는 범위 | "we only modify the inter-image attention, while preserving causal attention between text segments" | `sec/4_method.tex` 49행, 그림 3 캡션 20행 |
| 적용 층 | "we deploy SoFA every two layers rather than at every layer, while preserving causal attention in the remaining layers" | `sec/4_method.tex` 55행, `sec/5_experiment.tex` 38행 |
| σ 고르기 | "we determine σ using a 32-shot validation set per task" (과제마다 다름, 전역 최적값 없음) | `sec/5_experiment.tex` 38행, `sec/X_suppl.tex` 36행 |
| σ 격자와 범위 | 0, .25, .5, .75, 1 (표 `tab:sigma`), 최적값 .25(MVBench)–.75(NLVR2) | `sec/5_experiment.tex` 166–183행 |
| 정밀도 | FP16, Flash Attention | `sec/5_experiment.tex` 38행 |
| 공식 코드 | **공개되지 않음.** github.com/xytian1008/sofa 의 유일한 커밋(`16d8b8f`, 2025-06-12)은 README "Coming soon. Stay tuned." 한 줄 | 2026-12-09 확인 |

## 2. 구현 (`src/sofa.py`)과 원문이 정하지 않은 부분의 해석
1. **정규화.** 식 (2)를 글자 그대로 읽으면 softmax 뒤에 마스크를 곱해 행 합이 1이 아니게 된다. 본문의 "linear interpolation between … attention"에 따라 **각 마스크로 정규화한 두 attention의 선형 보간**으로 구현한다: A = (1−σ)·softmax(S + M_causal) + σ·softmax(S + M_bidir). 출력은 가중치에 선형이므로 out = (1−σ)·out_causal + σ·out_bidir로 계산한다.
2. **이미지 사이 블록.** M_bidir는 causal 마스크에서 "이미지 i의 토큰(질의) → 이미지 j > i의 토큰(키)" 블록만 연다. 이미지 토큰은 `<|vision_start|>`·`<|vision_end|>` 사이(`src.segments`). 표지 토큰과 텍스트 질의 행은 바꾸지 않는다. 우리 문항에서는 질문이 모든 사진 뒤에 오므로 **바뀌는 것은 사진 토큰의 hidden state뿐**이고, 답 토큰은 원래도 모든 사진을 본다.
3. **층.** "두 층마다"를 언어 모델의 짝수 번째 층(0, 2, 4, …)으로 읽는다 (7B 28층 중 14층, InternVL3 28층 중 14층).
4. **정밀도.** 기존 실험과 같이 본체 bf16, attention은 sdpa(fp32 누적), 마지막 logit fp32. 논문의 FP16·Flash Attention과 다르다.
- CPU 테스트 (`tests/test_sofa.py`, 7개 통과): 마스크가 이미지 i → j>i 블록만 여는지, 한 층의 출력이 손으로 계산한 보간과 같은지(σ = 0, .25, 1, 행 합 1), 소형 무작위 Qwen2.5-VL에서 σ=0이 바닐라 sdpa와 같은지(차이 < 1e-4), σ>0이면 짝수 층에만 적용되고 사진 1장일 때는 그대로인지.

## 3. σ 선택과 실행
- **σ는 val에서만 고른다** (test에서 고르지 않음). 데이터: `coco2017_seed1/val.jsonl` (1,600문항, train2017 사진). 논문은 32개 예시를 썼지만, 우리는 신뢰구간이 의미 있도록 val 전체를 쓴다 (사실을 기록).
- 기준: **val의 ∀ AUC(N 전체)가 가장 높은 σ** = σ*. ∀ 희석을 고치는 데 가장 유리한 σ를 SoFA에 주는 것이다 (우리 주장에 가장 불리한 선택). 동률이면 작은 σ.
- 실행: 모델 Qwen2.5-VL-7B, InternVL3-8B. val은 σ ∈ {.25, .5, .75, 1}(σ=0은 기존 바닐라 val csv). test seed 1은 σ ∈ {0, .25, .5, .75, 1} 전부 (σ=0은 재현 점검을 겸한다: 기존 바닐라 test csv와 m 차이 < 1e-2).
- **판정은 σ*의 test 결과로만** 한다. 나머지 σ의 test 결과는 미리 정한 보조 결과(σ에 따른 추세)로 보고한다.

## 4. 지표
- ∀ AUC (N별, 전체), 최소 쌍 Δ와 γ (쌍 재추출 2,000회), ∃ AUC.
- **위치 편향 지표 (∃):** exists_yes에서 "있음" 사진의 상대 위치 구간(앞 1/3, 가운데, 뒤 1/3)별 정확도(임계값 0)와 평균 m, N = 6·8. 편차 = 구간 최대 − 최소.
- **반례 자리별 Δ (∀):** forall_no의 "없음" 사진 상대 위치 구간별 Δ(N=2와 N=8). 2번 실험(위치 편향 정리)의 함수가 있으면 그것을 쓴다.
- m1 상한: 기존 바닐라 m1 (SoFA는 사진 1장이면 바뀌지 않으므로 같은 값이다).

## 5. 경쟁 가설과 판정 기준
| 가설 | ∃ 위치 편차 | ∀ γ (σ*) | ∀ AUC 변화 (σ*, test 전체) |
|---|---|---|---|
| H-position: 희석은 위치 편향이다 | 줄어듦 | CI 상한 < 0.5 | +.10 이상 |
| H-aggregation: 위치 편향과 별개의 집계 문제다 | 줄어듦 | CI 하한 > 0.5 | < +.05 |
| H-nothing: SoFA가 이 과제에서 아무것도 바꾸지 못한다 | 그대로 (편차 감소 < 10%) | 그대로 | ≈ 0 |

## 6. 사전 예측 (실행 전 기록 2026-12-09 21:12 한국시간 — 처음 커밋 9e0bcc0 에 적은 "22:10"은 잘못 적은 시각이라 커밋 시각으로 정정했다. 예측 내용은 바꾸지 않았다. SoFA의 결과는 아무것도 보지 않았다)
- **P160 (위치 편향은 줄어든다, 확신 중간)**: 두 모델 중 1개 이상에서 σ*의 ∃ 위치 편차(정확도, N = 6·8 합침)가 바닐라보다 25% 이상 작다.
- **P161 (주 예측, 희석은 남는다)**: 두 모델 모두 σ*의 ∀ γ CI 하한 > 0.5.
- **P162 (상한과의 격차)**: 두 모델 모두 σ*의 ∀ AUC(N=8)가 바닐라 m1 상한보다 .10 이상 낮다.
- **P163 (개선 폭)**: 두 모델 모두 σ*의 test ∀ AUC(N 전체) − 바닐라 < +.05. 같은 seed의 b 학생 개선 폭(기존 결과)보다 작다.
- **P164 (자리와 무관한 희석)**: 두 모델 모두 σ*에서 반례 위치 구간(앞·가운데·뒤) 각각의 평균 Δ(N=8)가 평균 Δ(N=2)의 절반보다 작다.

## 7. 결과에 따른 논문 문장
| 결과 | 논문 문장 (초안) |
|---|---|
| H-aggregation (P160·P161 맞음) | "SoFA, which removes position bias by softening inter-image causal attention, reduces the positional spread on any-questions (… → …) but leaves counterexample dilution intact (γ = … [CI]); dilution is not a by-product of position bias." |
| P160 틀림, P161 맞음 (SoFA가 이 과제의 위치 편향도 못 줄임) | "In our setting the answer token already attends to all images, and softening inter-image attention changes neither positional spread nor dilution." 위치 편향 반론에는 2번 실험(자리별 Δ)을 주 근거로 쓴다 |
| H-position (P161 틀림) | 주장을 고친다: 희석의 일부가 이미지 사이 causal attention에서 온다고 적고, 그 크기를 보고한다. 진단 절에 SoFA를 대안 설명의 부분적 근거로 둔다 |
| 판정 경계 (γ CI가 0.5를 포함) | 숫자를 그대로 적고 "약해지지만 사라지지 않는다"로 쓴다 |

## 8. 비용
| 항목 | 실행 | GPU시간 |
|---|---|---|
| val σ 4개 × 2모델 | 1,600문항 × 8 | 약 1.7 |
| test σ 5개 × 2모델 | 1,600문항 × 10 | 약 2.2 |
| **합** | 28,800 forward | **약 4** (짝수 층에서 attention을 두 번 계산해 바닐라보다 약 1.3–1.5배. VRAM 7B 약 20GB) |
