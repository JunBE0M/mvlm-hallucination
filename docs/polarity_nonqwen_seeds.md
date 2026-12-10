# 극성 세트 분할 2·3: Idefics3-8B, Gemma 4 12B (설계, 실행 전 기록 2026-12-10 23:35 한국시간)

- 상태: **설계.** 실행 전. 예측을 커밋한 뒤 GPU에서 실행한다 (커밋·push는 사용자 승인 뒤).
- 이유: 논문 표 1의 Any γ와 극성 2×2(S2)에서 이 두 모델만 분할 1개로 계산되어 †가 붙어 있다. 다른 5개 모델과 같이 분할 3개로 맞춘다. 사용자 결정 (2026-12-10 "이거 구현만 하려고 그래 나머지 말고").
- 범위: 이 실행만 한다. MuirBench, CICA, 예측 번호 충돌 정리(P135–P138)는 이 문서의 범위가 아니다.
- 예측 번호: P190–P191 (main의 번호 배분이 P189까지 쓰므로 그다음).

## 1. 이 기록 전에 본 것
- 두 모델의 분할 1 극성 결과 전부 (`results/polarity/analysis/cells_idefics3.csv`, `cells_gemma4.csv`, `polarity_check.md` 8절).

| 칸 (분할 1) | Idefics3 γ [95% CI] / 판정 | Gemma 4 γ [95% CI] / 판정 |
|---|---|---|
| All | 1.31 [1.11, 1.54] / 희석 있음 | 0.90 [0.75, 1.07] / 희석 있음 |
| NotAll | 2.03 [1.65, 2.81] / 희석 있음 | 0.59 [0.41, 0.76] / 중간 |
| Any | 0.20 [0.13, 0.27] / 희석 없음 | 0.03 [−0.03, 0.09] / 희석 없음 |
| None | 0.50 [0.40, 0.60] / 중간 | 0.00 [−0.07, 0.07] / 희석 없음 |

- 주 테스트(분할 1–3) 결과: All AUROC N=2 → 8 (Idefics3 .835 → .594, Gemma .903 → .712), All γ 1.19 [1.07, 1.31], 0.78 [0.70, 0.87] (`results_all_1204.md` 4-9절). Any AUROC (N=2 → 8) .993 → .951, .995 → .970.
- **극성 분석의 All 칸은 주 테스트의 All 최소 쌍을 그대로 쓴다** (`scripts/polarity_analysis.py` `load_subject`). 그래서 All 칸은 이미 본 자료이고 예측 대상이 아니다. 새 자료는 NotAll, Any, None 칸이다.
- 분할 2·3 극성 결과는 없다 (실행하지 않았음).

## 2. 방법 (2026-12-04 세션과 같음)
- 명령 (`logs/run/session1204/s_run.sh`의 `pol` 함수 중 분할 2·3 주 문형):
  `env COMPUTE_LOG=results/polarity/compute/runs.csv python -m src.track src.run_eval --model {idefics3-8b|gemma4-12b} --questions data/polarity/polarity_s{2|3}_main.jsonl --out results/polarity/raw/pol_s{2|3}_main_e1_{idefics3|gemma4}.csv`
- 실행 4개 (모델 2 × 분할 2), 문항 3,600 × 4 = 14,400. 보조 문형(aux)은 다른 5개 모델과 같이 분할 1만 쓴다 (분할 2·3은 주 문형만).
- 모델 snapshot 고정 (2026-12-04와 같음, `results/session1204/run.json`): Idefics3 `fddb4ff79181e55a994674777e06cd5456ce3dc3`, Gemma 4 `43c9d014b231474fa7212dbb48a762566c2b255d`.
- 문항 파일은 `data/polarity/manifest_s{2,3}.json`의 sha256으로 확인한 뒤 실행한다. 사진은 `data/polarity/images_s{2,3}.txt` (COCO val2017).
- 코드 변경 없음.

## 3. 품질 점검 (본 실행 전 관문)
- 각 모델로 **분할 1** 극성 주 문형 앞 24문항(`--limit 24`)을 다시 돌려 기존 결과(`results/polarity/raw/pol_s1_main_e1_{tag}.csv`)와 문항별 점수 m을 비교한다.
- 기준: 차이의 최댓값 < 0.05. 넘으면 본 실행을 하지 않고 원인(환경, snapshot)을 본다.
- 점검 출력은 서버의 임시 폴더에 두고 결과 파일로 쓰지 않는다.

## 4. 분석 (코드 변경 없음)
- `python scripts/polarity_analysis.py --models idefics3 gemma4 --seeds 1 2 3 --students --out results/polarity/analysis_nonqwen3`
  - 기존 `results/polarity/analysis/`는 건드리지 않는다. 쌍 재추출 2,000회 (기본값).
  - 칸별 판정은 `polarity_check.md`의 기준을 그대로 쓴다: "희석 있음" = γ CI 하한 > 0.5 이고 AUC(N=2) − AUC(N=8) ≥ .08, "희석 없음" = γ CI 상한 < 0.5 이거나 N=8 AUC ≥ .93, 그 밖은 "중간".
  - 출력의 "사전 예측 판정 (모델 5개)" 줄(P80–P87)은 5개 모델용이라 판정에 쓰지 않는다.
- CPU 확인 (2026-12-10, 이 기록 전): 같은 명령을 `--seeds 1`로 돌리면 기존 칸별 점 추정이 그대로 나온다 (예: Idefics3 Any 0.20, Gemma 4 Any 0.03). 신뢰구간은 재추출 난수 순서가 달라 둘째 자리까지 달라질 수 있다 (예: Idefics3 All 상한 1.53 대 1.54).

## 5. 결과 사용 규칙 (결과와 관계없이 적용)
- 표 1의 두 모델 Any γ와 극성 2×2의 두 모델 칸은 **분할 3개 값으로 바꾸고 †를 뗀다.** 분할 1 값은 부록에 그대로 둔다.
- 분할을 빼거나, 결과를 보고 분할 1 값과 3개 값 가운데 고르지 않는다.
- 품질 점검에 실패해 실행하지 못하면 †를 그대로 두고 그 사실을 적는다.

## 6. 사전 예측
- **P190 (주 예측, Any는 희석되지 않는다, 확신 높음)**: 두 모델 모두 Any 칸(분할 1–3)의 판정이 "희석 없음"이다.
- **P191 (부정 문형의 극성 비대칭, 확신 중간)**: 두 모델 모두 NotAll γ의 점 추정이 None γ의 점 추정보다 0.3 이상 크다 (없음 사진이 답을 정하는 칸이 있음 사진이 답을 정하는 칸보다 더 희석된다).
- 예측하지 않고 그대로 보고하는 것: NotAll·None 칸 판정 (분할 1에서 Gemma NotAll "중간", Idefics3 None "중간"), 가설 패턴 (H-E 등).

## 7. 결과에 따른 논문 문장
| 결과 | 문장 |
|---|---|
| P190 맞음 | 표 1의 †를 뗀다. "Any γ의 95% CI 상한은 7개 모델 모두 0.5 미만이다" (다른 5개 모델 상한 0.02–0.32). |
| P190 틀림 | 숫자를 그대로 적는다. 그 모델은 "Any에서도 약한 희석이 있다"로 적고, S2의 범위 문장을 모델별로 고친다. |
| P191 맞음 | 극성 2×2의 부정 문형 대비를 7개 모델로 적는다. |
| P191 틀림 | 그 모델에서는 NotAll·None 대비를 주장하지 않고 숫자만 부록에 적는다. |

## 8. 비용과 서버
- 분할 1 실행 시간 (RTX 4090 48GB, `results/polarity/compute/runs.csv`): Idefics3 3,861초 (VRAM 18.1GB), Gemma 4 4,482초 (27.0GB).
- 4개 실행 약 4.6 GPU시간. **Gemma 4가 24GB를 넘으므로 48GB GPU가 필요하다.** 48GB 4장이면 약 80분, 2장이면 약 2.5시간 (모델마다 한 장).
- 서버 스크립트: `logs/run/pol_seeds/prep.sh` (레포·패키지·모델), `logs/run/pol_seeds/run.sh` (해시 확인 → 사진 → 품질 점검 → 본 실행). `logs/run/`은 git 추적 대상이 아니므로 서버에 직접 올린다.
- 실행 기록: `results/polarity/run_nonqwen3.json` (`src.run_manifest`, 예측 커밋 해시 포함), `results/polarity/pip_freeze_nonqwen3.txt`, 시간은 `results/polarity/compute/runs.csv`.

## 9. 결과
(실행 뒤 이 절에 적는다.)
