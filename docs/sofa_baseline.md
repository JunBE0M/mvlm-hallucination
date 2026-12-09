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

## 9. 결과 (2026-12-10 03:55 한국시간. 실행 2026-12-10 03:01–03:50, RTX 4090 48GB 4장)
- 계산: `scripts/sofa_analysis.py`. 출력은 `results/sofa/analysis/` (`sofa.txt`, `summary.csv`). 재추출은 2,000회이고, 쌍 재추출과 클래스 재추출을 모두 했다.
- 실행: 18개 모두 종료 코드 0.
- 4·6절이 정하지 않은 해석은 분석 코드 첫머리에 결과를 보기 전에 적었다 (커밋 141e51c).
  - 바닐라 = 같은 코드의 σ=0.
  - ∃ 자리 = floor(3·pos/N).
  - P164의 가운데 구간은 Δ(8)을 Δ(4)의 절반과 비교한다.

### 9-1. σ 선택 (val, ∀ AUC N 전체)
| σ | 0 | .25 | .5 | .75 | 1 |
|---|---|---|---|---|---|
| 7B | **.7164** | .7163 | .7145 | .7105 | .7063 |
| InternVL3 | **.7807** | .7798 | .7779 | .7772 | .7755 |

- **두 모델 모두 σ* = 0이다.** val에서 SoFA를 켜는 어떤 σ도 ∀ AUC를 올리지 못하고, σ가 클수록 조금씩 낮아진다.
- 그래서 3절 규칙대로 판정에 쓰는 "SoFA σ*"는 SoFA를 끈 것과 같다. 아래 판정은 이 사실을 전제로 읽는다.

### 9-2. 재현 점검: 기준 초과 (사실대로 기록)
- σ=0 test 대 기존 바닐라 test의 최대 |Δm|: 7B .316 (평균 .056), InternVL3 .440 (평균 .087). **기준 1e-2를 넘었다.**
  - 판정 일치는 99.75% / 99.88%이고, 점수 상관은 .9999다. ∀ AUC는 소수 셋째 자리까지 같다 (.748, .797).
- 원인은 SoFA 경로이고 서버 환경이 아니다. 같은 서버에서 바닐라 코드(`run_eval`)로 다시 돌린 seed 1 test 앞 24문항은 기존 결과와 점수 차이가 0.0000이다 (`logs/run/rep/rep_compare.txt`). 반면 같은 24문항에서 SoFA σ=0과의 차이는 최대 .20(7B) / .30(InternVL3)이다.
  - SoFA 경로는 모델을 `eager`로 불러, 명시적 덧셈 마스크와 함께 sdpa를 부른다. 바닐라는 sdpa의 causal 경로를 쓴다.
  - 그래서 GPU에서 다른 attention 커널이 골라졌을 가능성이 있다. **확인하지 않았다.**
  - CPU 테스트(소형 무작위 모델, fp32)에서는 차이가 1e-4 미만이었다.
- 영향:
  - σ 사이의 비교는 모두 같은 SoFA 경로 안에서 했다 (val σ=0만 기존 바닐라 csv). 그래서 σ에 따른 추세와 판정은 이 차이의 영향을 받지 않는다.
  - 다만 val의 σ=0(기존 csv)과 σ>0(SoFA 경로)은 경로가 다르다. 7B에서 σ=0과 .25의 val 차이(.0001)는 이 경로 차이보다 작으므로, "σ*=0"은 "SoFA가 val ∀ AUC를 올리지 못한다"로만 읽는다.

### 9-3. test (seed 1)
| 모델 · σ | ∀ AUC 전체 | N=2 → N=8 | ∃ AUC | γ [쌍 CI] [클래스 CI] | ∃ 위치 편차 (앞/가운데/뒤 정확도, N=6·8) |
|---|---|---|---|---|---|
| 7B σ=0 (= σ*) | .748 | .861 → .659 | .985 | 1.06 [0.89, 1.24] [0.91, 1.21] | .206 (.697 / .667 / .873) |
| 7B σ=1 (보조) | .733 | .852 → .663 | .986 | 0.88 | .188 (.724 / .667 / .855) |
| InternVL3 σ=0 (= σ*) | .797 | .963 → .691 | .981 | 1.43 [1.29, 1.58] [1.30, 1.57] | .165 (.947 / .783 / .873) |
| InternVL3 σ=1 (보조) | .789 | .957 → .689 | .982 | 1.42 | .152 (.934 / .783 / .891) |

- 보조 결과 (σ에 따른 추세):
  - σ를 키우면 ∀ AUC 전체가 조금씩 내려간다 (7B −.015, InternVL3 −.008).
  - 7B의 γ는 1.06에서 0.88로 줄지만, 이것은 N=2의 AUC가 내려간 결과다. N=8의 AUC는 거의 그대로다 (.659 → .663).
  - ∃ 위치 편차는 σ=1에서만 조금 준다 (−9%, −8%).
- m1 상한 (N=8): 7B .989, InternVL3 .987. b 학생의 같은 seed 개선 폭: 7B +.169, InternVL3 +.140.

### 9-4. 사전 예측 판정
| 예측 | 결과 | 판정 |
|---|---|---|
| P160 위치 편향 감소 | σ*=0이라 감소 0% (두 모델) | **틀림** |
| P161 희석은 남는다 (주 예측) | γ CI 하한 0.89 / 1.29 > 0.5 | 맞음 |
| P162 상한과의 격차 | .329 / .296 ≥ .10 | 맞음 |
| P163 개선 폭 | +.000 / +.000 (< +.05, b의 +.169 / +.140보다 작음) | 맞음 |
| P164 자리와 무관한 희석 | InternVL3는 세 구간 모두 충족. 7B 앞 구간은 Δ 2.54 → 1.47 (58%, 절반보다 큼) | **틀림** (7B 앞 구간, `position_check.md`의 "주장 수정"과 같은 구간) |

- 합계: 맞음 3, 틀림 2.
- 가설 판정 (5절): **두 모델 모두 H-nothing.** ∃ 위치 편차 감소가 10% 미만이고, γ와 ∀ AUC는 그대로다.

### 9-5. 논문 문장 (7절 "P160 틀림, P161 맞음" 줄)
- "In our setting the answer token already attends to all images, and softening inter-image causal attention (SoFA) changes neither positional spread nor dilution: on validation data no σ > 0 improves ∀ AUC, and at every σ the counterexample signal still decays with N (γ ≥ 0.88; 7B and InternVL3)."
- 위치 편향 반론에는 2번 실험(`position_check.md`)의 자리별 Δ를 주 근거로 쓴다. SoFA는 보조다.
- 쓰지 않을 것: "SoFA가 희석을 줄이지 못한다"를 SoFA 원 논문의 설정(FP16, Flash Attention, 다른 과제)으로 일반화하는 것. 우리 구현과 과제에서의 결과라고 적는다.
