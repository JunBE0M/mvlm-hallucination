# GPU 세션 계획: 큰 모델 32B, POPE, SoFA를 한 서버에서 (프롬프트 8)

- 파일 이름: 프롬프트가 정한 `gpu_session_1207.md`를 그대로 쓴다. 실제 세션은 **2026-12-09**에 지금 인스턴스에서 한다.
- 승인과 위임:
  - 사용자는 다운로드와 재학습을 승인했다.
  - 2026-12-09에 "그냥 알아서 니가 다하셈"으로 설계 검토와 실행을 위임했다.
  - 예외가 둘 있다. 상용 모델 점검(`commercial_check.md`)은 비용 때문에 보류다. git push는 사용자가 한다.
- 대상 문서와 예측 커밋 (모두 결과를 보기 전에 커밋함):
  - `large_model.md` (P150–P156, `ab536dc`)
  - `general_ability.md` (POPE, P170–P174, `b3977e0`)
  - `sofa_baseline.md` (P160–P164, `9e0bcc0`)
  - 시각 정정 커밋: `da5f54e`
- 시작 조건: **세 문서의 예측 커밋이 원격에 올라간 뒤** (사용자가 push하고 확인하면 `logs/run/PUSHED`를 만든다). 그 전에는 큐가 기다린다.

## 1. 서버 구성 (지금 인스턴스)
| 항목 | 값 | 필요 조건 |
|---|---|---|
| GPU | RTX 4090 48GB × 4 | 32B bf16 (가중치 약 66GB)은 48GB × 2 이상이 필요하다. 2장 묶음 두 개(0·1, 2·3)로 나눠 쓴다 |
| 디스크 | 197GB 중 111GB 사용 | 모델 캐시 101GB (32B 66, 7B 16, InternVL3 16, 3B 7.5), COCO 사진 (train2017 23,995장 + val2017 5,000장), POPE val2014 500장 |
| 네트워크 | 이미 받음 | HF 모델 4개, COCO는 HF 미러 parquet에서 풀었다 (원 주소가 9KB/s로 느렸다) |
| 소프트웨어 | torch (cu13x), transformers 5.22.2, peft | 기존 결과와 같은 transformers 판. fp32 lm_head는 마지막 자리에만 쓴다 |

- 모델 스냅숏 (HF revision):
  - Qwen2.5-VL-7B `cc594898…`, Qwen2.5-VL-3B `66285546…`, InternVL3-8B-hf `259a3b64…`, Qwen2.5-VL-32B `7cfb30d7…`.
  - 7B와 InternVL3는 `openimages_check.md` 15-1절의 스냅숏과 같다.
- 저장소 경고: 이 인스턴스의 `/workspace`가 영구 볼륨인지 확인하지 않았다. 결과는 git으로 회수한다 (사용자 push). 인스턴스를 지우기 전에 push 확인이 필요하다.

## 2. 순서와 예상 시간
| 단계 | 작업 | GPU | 예상 GPU시간 | 벽시계 | 상태 (2026-12-09 22:40) |
|---|---|---|---|---|---|
| 0 | 체크포인트 재학습 13개 (가중치 분실) + 재학습 학생의 test 평가 (`raw/retrain/`) | 4장 각각 | 약 14 | 약 4.5시간 | 진행 중 (4개 학습 끝, 평가 중. 남은 9개) |
| 1 | 32B 점검: 단일 사진 20문항 (top-1이 Yes/No인지, fp32 일치, VRAM), 1장 대 2장 분할 일치 (7B 24문항) | 묶음 A | 약 0.3 | 약 10분 | PUSHED 대기 |
| 2 | 32B 바닐라 test seed 1–3, 극성 주 문형 seed 1, m1 (사진 한 장) seed 1–3 (shard 2개) | 묶음 A·B | 약 19 | 약 5시간 | 점검 통과 대기 |
| 3 | POPE 16개 (7B 바닐라 + 학생 7개, 3B·InternVL3 바닐라 + b seed 1–3) | 4장 각각 | 약 6.5 | 약 1.7시간 | 32B 끝 대기 |
| 4 | SoFA 18개 (7B·InternVL3, val σ 4개 + test σ 5개) | 4장 각각 | 약 4 | 약 1시간 | POPE 끝 대기 |
| 5 | 재현 점검: seed 1 test 앞 24문항을 바닐라 3개로 다시 돌려 기존 csv와 비교 (`scripts/rep_compare.py`) | 0번 | 0.05 | 5분 | SoFA 끝 대기 |
| **합** | | | **약 44** | **약 12–13시간** (push 시점에 따라 늦어짐) | |

- 순서의 까닭:
  - 큰 모델 다운로드는 먼저 걸어 두었다 (이미 끝남).
  - 재학습은 push와 무관하다. 그래서 push를 기다리는 동안 먼저 돌린다.
  - 32B는 2장씩 묶어야 해서 재학습이 끝난 GPU 쌍부터 시작한다.
  - POPE와 SoFA는 한 장으로 되므로 32B 뒤에 4장으로 나눠 돌린다.
- 32B의 첫 20분 실측 속도로 2단계 시간을 다시 계산해 `large_model.md`에 적는다 (그 문서 7절).

## 3. 실행 기록 (run.json)
세션이 끝나면 `results/session1209/run.json`을 만든다:
- 커밋 해시: 예측 커밋, 실행 코드 커밋. 작업 트리가 깨끗한지도 적는다.
- 모델 스냅숏 해시 (위 표).
- 라이브러리 판 (pip freeze).
- GPU, 실행 명령. 명령은 `results/coco2017_custom/compute/runs_session1209.csv`에서 가져온다.
- 결과 파일마다 sha256:
  - `results/large_model/`, `results/pope/raw/`, `results/sofa/raw/`, `results/coco2017_custom/raw/retrain/`, 새 `raw/vanilla/*qwen32b*`, `raw/m1/*qwen32b*`, `results/polarity/raw/*qwen32b*`.
- 재학습 체크포인트 (`ckpt/`)의 adapter 파일 sha256. 체크포인트는 git에 넣지 않는다.

## 4. 체크리스트
- [x] 예측 문서 3개 커밋 (결과 보기 전)
- [x] 사용자 push 확인 → `touch logs/run/PUSHED`
- [x] 모델 4개, COCO 사진, POPE 사진 받기
- [x] 재학습 시작 (원래 명령 그대로, 출력만 `raw/retrain/`)
- [x] 재학습 재현 점검: 재학습 학생의 test ∀ AUC가 기존 csv와 .005 이내인지 (`general_ability.md` 2절 기준). 어긋나면 POPE 결과에 "재학습한 학생"을 표시한다
- [x] 32B 점검 통과 (`results/large_model/CHECK_OK`). 실패하면 32B 본 실행을 하지 않고 POPE로 넘어간다 (큐가 자동으로 처리)
- [x] 32B 본 실행, m1 shard 합치기, 분석 → `large_model.md` 결과 절
- [x] POPE 16개 → 분석 → `general_ability.md` 결과 절
- [x] SoFA 18개 → val에서 σ* 고르기 → test 분석 → `sofa_baseline.md` 결과 절
- [x] 재현 점검 24문항 (`logs/run/rep/rep_compare.txt`): 판정 일치 100%, 점수 차이 최대 < 1e-3
- [x] run.json, sha256 기록, 커밋
- [ ] 사용자 push → 원격의 sha256 대조
- [ ] 인스턴스 정지 또는 삭제. 사용자 결정이다. 삭제 전에 push 확인이 필요하다 (`/workspace`가 영구인지 모름)

## 5. 실패할 때
- 32B 점검 실패 (top-1이 Yes/No가 아니거나 분할 불일치): 32B를 돌리지 않는다. `large_model.md`에 "판정 불가 (점검 실패)"로 적는다.
- OOM: 32B는 2장 묶음이라 장당 약 35GB다. OOM이 나면 `max_pixels`를 바꾸지 않고 판정 불가로 적는다 (해상도는 기존 결과와 같아야 한다).
- 큐 중단: 출력은 이어 쓰기(ResumableCsvWriter)라 같은 명령을 다시 실행하면 이어서 돈다.

## 5. 세션 결과 요약 (2026-12-10 03:55 한국시간)
- 실행 70건, 종료 코드 0이 아닌 것 0건, 합 24.8 GPU시간 (32B는 2장 묶음이라 실제로는 더 씀). 기록은 `results/session1209/run.json`이다 (결과 77개, adapter 13개의 sha256).
- 재학습: 13개 중 12개 재현. single_cnt는 "재학습한 학생"으로 표시한다.
- 32B (`large_model.md` 8절): H-persist. γ 1.10 [1.02, 1.19], 격차 .261. 맞음 6, 틀림 1.
- POPE (`general_ability.md` 9절): 판별력 11/11 유지. 맞음 4, 틀림 1 (P170: GT·CE의 기준점 이동).
- SoFA (`sofa_baseline.md` 9절): σ*=0, H-nothing. 맞음 3, 틀림 2. σ=0 재현은 기준을 넘었다 (경로 차이, 바닐라 재현은 0.0000).
- 재현 24문항: 3개 모델 모두 판정 일치 100%, 점수 차이 0.0000.
- 남은 것: 사용자 push → 원격 sha256 대조, 인스턴스 정지/삭제 (사용자 결정).
